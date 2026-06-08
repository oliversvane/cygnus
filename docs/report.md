# Stub / Incomplete Functionality Report

Snapshot date: 2026-04-15

This pass focuses specifically on places where the code exposes a feature surface, UI, or API shape that suggests functionality should exist, but the behavior is currently missing, partial, or contradictory.

## Findings

### High

1. The project-files issue-link flow is wired to the wrong API paths, so the UI cannot actually link or unlink issues.
   - The frontend hook posts to `/files/{fileId}/linked-issues` and deletes `/files/{fileId}/linked-issues/{issueId}` in [frontend/src/hooks/useProjectFiles.ts](/home/svane/projects/cygnus/frontend/src/hooks/useProjectFiles.ts:223).
   - The backend exposes `/files/{file_id}/links/issues` and `/files/{file_id}/links/issues/{issue_id}` in [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:276).
   - The file detail panel depends on those hooks for its `Link` and unlink actions in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:418).
   - Impact: the product surface exists, but the feature should fail at runtime with 404s.

2. The project-files upload hook expects the wrong response shape from the backend.
   - The backend upload route always returns `list[FileUploadResponse]`, even when only one file is posted, in [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:123).
   - The frontend upload hook types the response as a single `ProjectFileItem` in [frontend/src/hooks/useProjectFiles.ts](/home/svane/projects/cygnus/frontend/src/hooks/useProjectFiles.ts:167).
   - The Files page uses that hook in per-file `Promise.all(...)` uploads in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:632), so the mismatch is masked operationally but still wrong at the contract level.
   - Impact: the API and frontend are out of sync, which makes the feature brittle and likely to break once any response data is consumed directly.

3. The create-issue modal exposes an attachments UI, but the selected files are never uploaded or sent anywhere.
   - The modal keeps attachment state in [frontend/src/components/issue/CreateIssueModal.tsx](/home/svane/projects/cygnus/frontend/src/components/issue/CreateIssueModal.tsx:64) and renders an `Attachments` picker/list in [CreateIssueModal.tsx](/home/svane/projects/cygnus/frontend/src/components/issue/CreateIssueModal.tsx:281).
   - But the submit handler only calls `createIssue(...)` with issue fields in [CreateIssueModal.tsx](/home/svane/projects/cygnus/frontend/src/components/issue/CreateIssueModal.tsx:91), and the payload never includes `files`.
   - There is also no follow-up upload flow after creation; the only attachment hooks in the issue system are issue-key-based upload/delete calls in [frontend/src/hooks/useIssues.ts](/home/svane/projects/cygnus/frontend/src/hooks/useIssues.ts:157).
   - Impact: the UI strongly implies “create issue with attachments,” but those attachments are dropped on submit.

4. Folder move support in the project files backend is only partially implemented and cannot express “move to root.”
   - The API schema advertises folder move via `parent_id` in [backend/app/files/schemas.py](/home/svane/projects/cygnus/backend/app/files/schemas.py:11).
   - The service comment in [backend/app/files/service.py](/home/svane/projects/cygnus/backend/app/files/service.py:372) explicitly acknowledges the missing piece: moving to root would need a sentinel, but `None` is currently interpreted as “keep existing parent.”
   - The current implementation therefore cannot distinguish:
     - no parent change
     - move folder to root
   - Impact: folder moves are not decision-complete at the API/service layer even though the feature exists conceptually.

### Medium

5. The project files UI does not expose folder/file move actions even though the backend schemas and services support them.
   - The backend exposes folder updates and file updates with parent/folder movement fields in [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:78) and [backend/app/files/schemas.py](/home/svane/projects/cygnus/backend/app/files/schemas.py:69).
   - In the frontend, the Files page only exposes:
     - create folder
     - rename folder
     - delete folder
     - rename file
     - edit file description
     - upload new version
     - delete file
   - The current folder card only offers `Rename` and `Delete` in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:526).
   - The file detail panel only updates `name` and `description` in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:200).
   - Impact: the move capability exists in the backend contract but not in the product UI, so the feature is incomplete for users.

6. The project files delete-folder dialog promises recursive deletion, but the backend only supports deleting empty folders.
   - The UI confirmation says `"...and all its contents will be permanently deleted."` in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:979).
   - The backend explicitly refuses non-empty folders in [backend/app/files/service.py](/home/svane/projects/cygnus/backend/app/files/service.py:404), returning conflicts if subfolders or files exist.
   - Impact: this is an unfinished or misleading feature boundary. Either recursive delete is missing, or the UI copy is wrong.

7. Project file issue linking is still a low-level shell rather than a finished product flow.
   - The file detail panel uses a raw text input labeled `Issue ID to link…` in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:431).
   - Elsewhere in the product, issue interactions are generally based on searchable user-facing entities like issue keys, members, labels, and statuses rather than internal UUID entry.
   - Impact: even after the route mismatch is fixed, the feature still behaves like an engineer-only stub UI instead of a finished user workflow.

### Low

8. `AttachmentResponse.model_post_init()` is dead placeholder code.
   - The method contains only `pass` in [backend/app/attachments/schemas.py](/home/svane/projects/cygnus/backend/app/attachments/schemas.py:21).
   - The actual behavior for hiding `storage_path` happens in `model_dump()` just below it.
   - Impact: harmless, but it is a leftover stub that makes the schema look unfinished.

9. `UploadInitResponse` in the attachments schema looks like a dead leftover from an unfinished direct-upload design.
   - It is defined in [backend/app/attachments/schemas.py](/home/svane/projects/cygnus/backend/app/attachments/schemas.py:31).
   - I did not find any router or frontend usage for it during this pass.
   - Impact: likely unused scaffolding rather than active functionality.

## Summary

The strongest current incomplete area is the new project Files feature. It now has multiple end-to-end gaps:
- issue-link actions are wired to the wrong backend paths
- upload contract types are mismatched between frontend and backend
- move support exists in contracts but not in the UI
- folder moves cannot cleanly target root
- the delete-folder dialog promises recursive deletion that the backend does not implement

The most obvious older stub is still the create-issue attachment flow: users can pick files in the modal, but nothing happens with them.

## Recommended Fix Order

1. Fix the Files route/contract mismatches first:
   - align linked-issue endpoints
   - align upload response shapes
2. Fix or remove the create-issue attachments surface so it matches actual behavior.
3. Finish the Files move model end to end:
   - decide how “move to root” is represented
   - expose move actions in the UI
4. Align folder delete UX with backend behavior, or implement recursive delete if that is the intended product behavior.
5. Replace raw issue-ID linking in the Files UI with an issue picker/search flow.
6. Clean up dead placeholder schema code in attachments.
