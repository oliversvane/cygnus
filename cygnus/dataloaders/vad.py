from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Literal

import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl


# ---------------------------
# Worker seeding
# ---------------------------

def seed_worker(worker_id: int):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------
# Audio helpers
# ---------------------------

def safe_load_audio(path: str) -> Tuple[torch.Tensor, int]:
    wav, sr = torchaudio.load(path)  # [C, T]
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    wav = wav.to(torch.float32)
    return wav, sr


def resample_if_needed(wav: torch.Tensor, sr: int, target_sr: int) -> Tuple[torch.Tensor, int]:
    if sr == target_sr:
        return wav, sr
    wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav, target_sr


def rms(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x) + eps)


def db_to_linear(db: float) -> float:
    return 10 ** (db / 20.0)


# ---------------------------
# Augmentations (waveform-domain)
# ---------------------------

@dataclass
class AugmentConfig:
    p_noise_mix: float = 0.7
    snr_db_min: float = 0.0
    snr_db_max: float = 20.0

    p_static: float = 0.4
    static_db_min: float = -35.0
    static_db_max: float = -20.0

    p_downsample: float = 0.35
    downsample_sr_choices: Tuple[int, ...] = (8000, 12000, 16000)

    p_gain: float = 0.5
    gain_db_min: float = -6.0
    gain_db_max: float = 6.0

    p_polarity: float = 0.1
    p_timeshift: float = 0.2
    max_shift_ms: float = 15.0


class AudioAugment:
    def __init__(self, noise_dir: Optional[str], target_sr: int, cfg: AugmentConfig = AugmentConfig()):
        self.target_sr = target_sr
        self.cfg = cfg
        self.noise_files: List[str] = []

        if noise_dir and os.path.isdir(noise_dir):
            for fn in os.listdir(noise_dir):
                if fn.lower().endswith((".wav", ".flac", ".mp3", ".ogg", ".m4a")):
                    self.noise_files.append(os.path.join(noise_dir, fn))

    def _random_crop_or_tile(self, noise: torch.Tensor, length: int) -> torch.Tensor:
        T = noise.size(1)
        if T == length:
            return noise
        if T > length:
            start = random.randint(0, T - length)
            return noise[:, start:start + length]
        reps = (length + T - 1) // T
        tiled = noise.repeat(1, reps)
        return tiled[:, :length]

    def mix_noise(self, clean: torch.Tensor) -> torch.Tensor:
        if not self.noise_files or random.random() > self.cfg.p_noise_mix:
            return clean

        nf = random.choice(self.noise_files)
        noise, nsr = safe_load_audio(nf)
        noise, _ = resample_if_needed(noise, nsr, self.target_sr)
        noise = self._random_crop_or_tile(noise, clean.size(1))

        snr_db = random.uniform(self.cfg.snr_db_min, self.cfg.snr_db_max)
        clean_r = rms(clean)
        noise_r = rms(noise)

        desired_noise_r = clean_r / db_to_linear(snr_db)
        scale = (desired_noise_r / (noise_r + 1e-8)).item()
        return clean + noise * scale

    def add_static(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.cfg.p_static:
            return x
        rel_db = random.uniform(self.cfg.static_db_min, self.cfg.static_db_max)
        sig_r = rms(x).item()
        noise_r = sig_r * db_to_linear(rel_db)
        return x + torch.randn_like(x) * noise_r

    def random_downsample(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.cfg.p_downsample:
            return x
        lo_sr = min(random.choice(self.cfg.downsample_sr_choices), self.target_sr)
        if lo_sr == self.target_sr:
            return x
        y = torchaudio.functional.resample(x, self.target_sr, lo_sr)
        y = torchaudio.functional.resample(y, lo_sr, self.target_sr)
        return y

    def random_gain(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.cfg.p_gain:
            return x
        g = random.uniform(self.cfg.gain_db_min, self.cfg.gain_db_max)
        return x * db_to_linear(g)

    def polarity_flip(self, x: torch.Tensor) -> torch.Tensor:
        return -x if random.random() < self.cfg.p_polarity else x

    def time_shift(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.cfg.p_timeshift:
            return x
        max_shift = int(self.target_sr * (self.cfg.max_shift_ms / 1000.0))
        if max_shift <= 0:
            return x
        shift = random.randint(-max_shift, max_shift)
        if shift == 0:
            return x
        if shift > 0:
            return torch.cat([x[:, shift:], torch.zeros_like(x[:, :shift])], dim=1)
        shift = -shift
        return torch.cat([torch.zeros_like(x[:, :shift]), x[:, :-shift]], dim=1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self.polarity_flip(x)
        x = self.time_shift(x)
        x = self.random_gain(x)
        x = self.random_downsample(x)
        x = self.mix_noise(x)
        x = self.add_static(x)
        return torch.clamp(x, -1.0, 1.0)


# ---------------------------
# Dataset config
# ---------------------------

FeatureType = Literal["raw", "logmel"]

@dataclass
class DatasetConfig:
    # audio + framing
    target_sr: int = 16000
    frame_ms: float = 30.0
    hop_ms: Optional[float] = None      # None -> hop=frame (no overlap)
    window_sec: float = 4.0

    # feature
    feature_type: FeatureType = "logmel"
    n_mels: int = 64
    f_min: float = 50.0
    f_max: Optional[float] = None
    mel_norm: Optional[str] = "slaney"
    mel_power: float = 2.0

    # io
    audio_ext: str = "wav"

    # label mapping to VAD {0,1}
    label_to_vad: Optional[Dict[str, int]] = None

    # sampling strategy
    train: bool = True
    effective_length: int = 200000   # dataset length (sampler style)

    # speech-biased sampling
    p_speech_window: float = 0.6     # prob sample a window anchored to speech
    anchor_margin_sec: float = 0.5   # allow window start slightly before speech
    min_speech_sec_for_anchor: float = 0.08  # ignore ultra-short segments


# ---------------------------
# AVA VAD Dataset (sampler style)
# ---------------------------

class AVAVADDataset(Dataset):
    """
    CSV format: video_id, start, end, label
    Loads random windows from recordings; returns per-frame features and labels.

    Implements speech-biased sampling:
      with probability p_speech_window, sample a window start near a speech segment.
    """

    def __init__(
        self,
        csv_path: str,
        audio_root: str,
        noise_dir: Optional[str],
        cfg: DatasetConfig,
        aug_cfg: AugmentConfig = AugmentConfig(),
        allowed_videos: Optional[List[str]] = None,
    ):
        super().__init__()
        self.csv_path = csv_path
        self.audio_root = audio_root
        self.cfg = cfg

        if self.cfg.label_to_vad is None:
            self.cfg.label_to_vad = {
                "NO_SPEECH": 0,
                "CLEAN_SPEECH": 1,
                "SPEECH_WITH_MUSIC": 1,
            }

        self.frame_len = int(self.cfg.target_sr * (self.cfg.frame_ms / 1000.0))
        hop_ms = self.cfg.hop_ms if self.cfg.hop_ms is not None else self.cfg.frame_ms
        self.hop_len = int(self.cfg.target_sr * (hop_ms / 1000.0))

        self.augment = AudioAugment(noise_dir, self.cfg.target_sr, aug_cfg) if self.cfg.train else None

        # Parse CSV into segments
        self.segs: Dict[str, List[Tuple[float, float, int]]] = {}
        with open(csv_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                vid, s, e, lab = [x.strip() for x in line.split(",")]
                s = float(s); e = float(e)
                vad = int(self.cfg.label_to_vad.get(lab, 0))
                self.segs.setdefault(vid, []).append((s, e, vad))

        # filter videos if requested
        self.videos = sorted(self.segs.keys())
        if allowed_videos is not None:
            allowed = set(allowed_videos)
            self.videos = [v for v in self.videos if v in allowed]

        # sort segments, durations, and build speech index
        self.video_durations: Dict[str, float] = {}
        self.speech_segs: Dict[str, List[Tuple[float, float]]] = {}

        for vid in self.videos:
            segs = self.segs[vid]
            segs.sort(key=lambda t: t[0])

            dur = max(t[1] for t in segs)
            self.video_durations[vid] = dur

            sp = []
            for s, e, lab in segs:
                if lab == 1 and (e - s) >= self.cfg.min_speech_sec_for_anchor:
                    sp.append((s, e))
            self.speech_segs[vid] = sp

        # sampling distribution proportional to duration
        durs = [self.video_durations[v] for v in self.videos]
        total = sum(durs) + 1e-9
        self.video_probs = [d / total for d in durs]

        # mel transforms
        if self.cfg.feature_type == "logmel":
            f_max = self.cfg.f_max if self.cfg.f_max is not None else self.cfg.target_sr / 2

            n_fft = 1
            while n_fft < self.frame_len:
                n_fft *= 2

            self.melspec = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.cfg.target_sr,
                n_fft=n_fft,
                win_length=self.frame_len,
                hop_length=self.hop_len,
                n_mels=self.cfg.n_mels,
                f_min=self.cfg.f_min,
                f_max=f_max,
                power=self.cfg.mel_power,
                norm=self.cfg.mel_norm,
                center=False,  # align frames in time
            )
            self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power")

    def __len__(self) -> int:
        return int(self.cfg.effective_length)

    def _audio_path(self, vid: str) -> str:
        return os.path.join(self.audio_root, f"{vid}.{self.cfg.audio_ext}")

    def _sample_video(self) -> str:
        return random.choices(self.videos, weights=self.video_probs, k=1)[0]

    def _sample_start_uniform(self, vid: str) -> float:
        dur = self.video_durations[vid]
        w = self.cfg.window_sec
        if dur <= w:
            return 0.0
        return random.uniform(0.0, dur - w)

    def _sample_start_speech_biased(self, vid: str) -> Optional[float]:
        """
        Picks a random speech segment and anchors window start near it.
        Returns None if no speech segments exist for this vid.
        """
        sp = self.speech_segs.get(vid, [])
        if not sp:
            return None

        dur = self.video_durations[vid]
        w = self.cfg.window_sec
        if dur <= w:
            return 0.0

        s, e = random.choice(sp)

        # choose an anchor point inside the speech segment
        anchor = random.uniform(s, e)

        # start so that window includes anchor, with some margin allowing earlier start
        margin = self.cfg.anchor_margin_sec
        start_min = max(0.0, anchor - margin)
        start_max = min(dur - w, anchor)  # ensure anchor in [start, start+w]
        if start_max < start_min:
            start = max(0.0, min(dur - w, anchor - w * 0.5))
        else:
            start = random.uniform(start_min, start_max)
        return start

    def _sample_video_and_start(self) -> Tuple[str, float]:
        vid = self._sample_video()

        if self.cfg.train and random.random() < self.cfg.p_speech_window:
            start = self._sample_start_speech_biased(vid)
            if start is not None:
                return vid, start

        return vid, self._sample_start_uniform(vid)

    def _load_window(self, vid: str, start_sec: float) -> torch.Tensor:
        path = self._audio_path(vid)
        wav, sr = safe_load_audio(path)
        wav, _ = resample_if_needed(wav, sr, self.cfg.target_sr)

        start_samp = int(start_sec * self.cfg.target_sr)
        num_samp = int(self.cfg.window_sec * self.cfg.target_sr)
        end_samp = start_samp + num_samp

        if start_samp >= wav.size(1):
            return torch.zeros(1, num_samp, dtype=torch.float32)

        chunk = wav[:, start_samp:end_samp]
        if chunk.size(1) < num_samp:
            pad = torch.zeros(1, num_samp - chunk.size(1), dtype=torch.float32)
            chunk = torch.cat([chunk, pad], dim=1)
        return chunk

    def _labels_for_window(self, vid: str, start_sec: float, n_frames: int) -> torch.Tensor:
        segs = self.segs[vid]
        labels = torch.zeros(n_frames, dtype=torch.long)

        frame_times = start_sec + (torch.arange(n_frames) * (self.hop_len / self.cfg.target_sr))

        j = 0
        for i, t in enumerate(frame_times.tolist()):
            while j + 1 < len(segs) and segs[j][1] <= t:
                j += 1
            s, e, lab = segs[j]
            labels[i] = lab if (s <= t < e) else 0

        return labels

    def _wave_to_raw_frames(self, wav: torch.Tensor) -> torch.Tensor:
        T = wav.size(1)
        if T < self.frame_len:
            wav = torch.cat([wav, torch.zeros(1, self.frame_len - T, dtype=wav.dtype)], dim=1)

        frames = wav.unfold(dimension=1, size=self.frame_len, step=self.hop_len).squeeze(0).contiguous()
        frames = frames - frames.mean(dim=1, keepdim=True)
        frames = frames / frames.std(dim=1, keepdim=True).clamp_min(1e-5)
        return frames

    def _wave_to_logmel(self, wav: torch.Tensor) -> torch.Tensor:
        m = self.melspec(wav)     # [1, n_mels, N]
        m = self.to_db(m)
        m = m.squeeze(0).transpose(0, 1).contiguous()  # [N, n_mels]
        m = m - m.mean(dim=1, keepdim=True)
        m = m / m.std(dim=1, keepdim=True).clamp_min(1e-5)
        return m

    def __getitem__(self, idx: int):
        vid, start = self._sample_video_and_start()
        wav = self._load_window(vid, start)

        if self.augment is not None:
            wav = self.augment(wav)

        if self.cfg.feature_type == "raw":
            feats = self._wave_to_raw_frames(wav)   # [N, frame_len]
        else:
            feats = self._wave_to_logmel(wav)       # [N, n_mels]

        n_frames = feats.size(0)
        labels = self._labels_for_window(vid, start, n_frames)
        length = torch.tensor(n_frames, dtype=torch.long)
        return feats, labels, length


# ---------------------------
# Collate: pad variable length
# ---------------------------

def vad_collate(batch):
    lengths = torch.stack([b[2] for b in batch], dim=0)
    max_len = int(lengths.max().item())
    feat_dim = batch[0][0].size(1)

    B = len(batch)
    x = torch.zeros(B, max_len, feat_dim, dtype=torch.float32)
    y = torch.zeros(B, max_len, dtype=torch.long)
    mask = torch.zeros(B, max_len, dtype=torch.bool)

    for i, (feats, labels, L) in enumerate(batch):
        L = int(L.item())
        x[i, :L] = feats
        y[i, :L] = labels
        mask[i, :L] = True

    return x, y, lengths, mask


# ---------------------------
# DataModule (split by video-id)
# ---------------------------

class AVAVADDataModule(pl.LightningDataModule):
    def __init__(
        self,
        csv_path: str,
        audio_root: str,
        noise_dir: Optional[str],
        cfg: DatasetConfig,
        batch_size: int = 16,
        num_workers: int = 6,
        val_frac: float = 0.05,
        seed: int = 1234,
        aug_cfg: AugmentConfig = AugmentConfig(),
    ):
        super().__init__()
        self.csv_path = csv_path
        self.audio_root = audio_root
        self.noise_dir = noise_dir
        self.cfg = cfg
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_frac = val_frac
        self.seed = seed
        self.aug_cfg = aug_cfg

        self.train_ds: Optional[AVAVADDataset] = None
        self.val_ds: Optional[AVAVADDataset] = None

    def setup(self, stage: Optional[str] = None):
        # build full dataset once to get video list
        tmp_cfg = DatasetConfig(**{**self.cfg.__dict__, "train": False, "effective_length": 1})
        tmp = AVAVADDataset(
            csv_path=self.csv_path,
            audio_root=self.audio_root,
            noise_dir=None,
            cfg=tmp_cfg,
            aug_cfg=self.aug_cfg,
            allowed_videos=None,
        )
        vids = tmp.videos[:]
        rng = random.Random(self.seed)
        rng.shuffle(vids)

        n_val = max(1, int(len(vids) * self.val_frac))
        val_vids = vids[:n_val]
        train_vids = vids[n_val:]

        train_cfg = DatasetConfig(**{**self.cfg.__dict__, "train": True})
        val_cfg = DatasetConfig(**{**self.cfg.__dict__, "train": False, "p_speech_window": 0.0})

        self.train_ds = AVAVADDataset(
            csv_path=self.csv_path,
            audio_root=self.audio_root,
            noise_dir=self.noise_dir,
            cfg=train_cfg,
            aug_cfg=self.aug_cfg,
            allowed_videos=train_vids,
        )
        self.val_ds = AVAVADDataset(
            csv_path=self.csv_path,
            audio_root=self.audio_root,
            noise_dir=None,
            cfg=val_cfg,
            aug_cfg=self.aug_cfg,
            allowed_videos=val_vids,
        )

    def train_dataloader(self):
        assert self.train_ds is not None
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            shuffle=False,  # dataset is sampler-style
            collate_fn=vad_collate,
            worker_init_fn=seed_worker,
            persistent_workers=(self.num_workers > 0),
        )

    def val_dataloader(self):
        assert self.val_ds is not None
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            shuffle=False,
            collate_fn=vad_collate,
            worker_init_fn=seed_worker,
            persistent_workers=(self.num_workers > 0),
        )

