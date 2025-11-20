from cygnus.models.vad.rnn import run_optuna_search

study = run_optuna_search(
    csv_path="cygnus/data/ava_speech/ava_speech_labels_v1.csv",
    audio_root="cygnus/data/ava_speech/audio",
    noise_dir="cygnus/data/musan/musan/noise/",
    n_trials=50,
    storage="sqlite:///optuna_vad.db",
    study_name="vad_rnn_search",
)
print(study.best_trial.params)
