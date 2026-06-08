# Backend/API Findings

This report focuses on backend-facing problems: API contract mismatches, routes that exist in the backend but are not consumable cleanly from the frontend, and flows that present functionality in the UI without a working backend path behind them.

Snapshot note: line numbers may drift if files are changing while this report is being read.

## High severity

### 1. Project file issue-link routes are mismatched between frontend and backend

The new Files feature has a concrete route mismatch for issue linking.

- Frontend hook calls:
  - `POST /workspaces/{workspace}/projects/{project}/files/{fileId}/linked-issues`
  - `DELETE /workspaces/{workspace}/projects/{project}/files/{fileId}/linked-issues/{issueId}`
  - Source: [frontend/src/hooks/useProjectFiles.ts](/home/svane/projects/cygnus/frontend/src/hooks/useProjectFiles.ts:223)
- Backend actually exposes:
  - `POST /workspaces/{workspace_slug}/projects/{project_key}/files/{file_id}/links/issues`
  - `DELETE /workspaces/{workspace_slug}/projects/{project_key}/files/{file_id}/links/issues/{issue_id}`
  - Source: [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:276)

Impact:
- issue linking from the Files UI should fail at runtime with `404` or equivalent route errors
- unlink should fail the same way

Recommendation:
- choose one path shape and standardize both sides
- since the backend route already looks consistent with the rest of the file router, updating the frontend hook is probably the smaller fix

### 2. Create-issue attachments are still a dead-end flow

The create issue modal exposes attachment selection, but the selected files are not included in the issue creation flow and are never uploaded afterward.

- Attachment state and picker UI exist in [frontend/src/components/issue/CreateIssueModal.tsx](/home/svane/projects/cygnus/frontend/src/components/issue/CreateIssueModal.tsx:64) and [frontend/src/components/issue/CreateIssueModal.tsx](/home/svane/projects/cygnus/frontend/src/components/issue/CreateIssueModal.tsx:281)
- The submit path only sends the issue payload in [frontend/src/components/issue/CreateIssueModal.tsx](/home/svane/projects/cygnus/frontend/src/components/issue/CreateIssueModal.tsx:91)
- Attachment upload hooks are issue-key scoped and only usable after an issue already exists in [frontend/src/hooks/useIssues.ts](/home/svane/projects/cygnus/frontend/src/hooks/useIssues.ts:146)

Impact:
- users can select files during issue creation and reasonably expect them to be attached
- those files are silently ignored

Recommendation:
- either remove attachment selection from create-issue until it works, or
- after successful issue creation, upload the selected files through the existing issue attachment flow using the returned issue key

## Medium severity

### 3. Project file upload response shape is inconsistent

The backend upload route always returns a list of uploaded items, but the frontend hook types the result as a single file item.

- Backend upload route returns `list[schemas.FileUploadResponse]` in [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:123)
- Frontend upload hook expects `ProjectFileItem` in [frontend/src/hooks/useProjectFiles.ts](/home/svane/projects/cygnus/frontend/src/hooks/useProjectFiles.ts:167)
- The shared upload helper simply returns parsed JSON in [frontend/src/lib/api.ts](/home/svane/projects/cygnus/frontend/src/lib/api.ts:67)

Why this has not exploded everywhere:
- the current page calls the upload hook once per selected file in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:632)
- that means each response is usually a one-element array, which the UI may not use deeply enough to fail immediately

Impact:
- the frontend/backend contract is still wrong
- future refactors or consumers of the hook are likely to break
- TypeScript types are currently hiding a real runtime shape mismatch

Recommendation:
- either make the backend return a single item for single-file upload, or
- type the frontend hook as returning an array and normalize at the hook boundary

### 4. Folder move API cannot express “move to root”

Folder update currently cannot distinguish between:
- “leave `parent_id` unchanged”
- “set `parent_id` to null and move this folder to root”

Evidence:
- `FolderUpdate.parent_id` is optional/nullable in [backend/app/files/schemas.py](/home/svane/projects/cygnus/backend/app/files/schemas.py:11)
- The service treats `None` as “no move requested” in [backend/app/files/service.py](/home/svane/projects/cygnus/backend/app/files/service.py:356)
- There is even an in-code comment noting that moving to root would need a sentinel in [backend/app/files/service.py](/home/svane/projects/cygnus/backend/app/files/service.py:372)

Impact:
- the backend contract is incomplete for a normal folder-management action
- even if the UI adds move support, it cannot cleanly target root with the current API semantics

Recommendation:
- use an explicit sentinel such as:
  - omitted field = no change
  - `parent_id = null` = move to root
- or introduce a dedicated move endpoint that makes the intent explicit

### 5. Folder deletion behavior is contradicted by the UI contract

The backend only allows deletion of empty folders, but the Files page confirmation dialog promises recursive deletion.

- Backend rejects non-empty folders in [backend/app/files/service.py](/home/svane/projects/cygnus/backend/app/files/service.py:391)
- The UI says the folder “and all its contents will be permanently deleted” in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:973)

Impact:
- users are told a stronger capability exists than the backend actually supports
- this makes failures look random or broken rather than intentional

Recommendation:
- either implement recursive folder deletion for real, or
- change the UI copy to say only empty folders can be deleted

### 6. File move functionality exists in backend contracts but not in the current Files UI

The backend supports moving files and folders, but the frontend surface is still incomplete.

- Folder update route exists in [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:78)
- File update route exists in [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:182)
- Update schemas include movement fields in [backend/app/files/schemas.py](/home/svane/projects/cygnus/backend/app/files/schemas.py:11) and [backend/app/files/schemas.py](/home/svane/projects/cygnus/backend/app/files/schemas.py:69)
- The current Files page only exposes rename/delete on folders and rename/description/version/delete on files in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:503) and [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:1052)

Impact:
- backend capability exists but is effectively unreachable from the product
- this is not a pure backend bug, but it is still an unfinished API-backed feature

Recommendation:
- add move actions in the UI after the `move to root` API ambiguity is fixed

## Low severity

### 7. Project file to issue linking still exposes a raw UUID-style workflow

The Files page currently asks for a raw issue ID string to create a link.

- UI textbox in [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:430)
- Backend route expects `issue_id` in [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:288)

Impact:
- this is a poor product surface for an otherwise higher-level feature
- it leaks internal identifiers into a user workflow
- it makes linking feel like a stub rather than a finished feature

Recommendation:
- replace the raw text input with an issue picker/search by issue key or title
- keep the backend route accepting `issue_id`, but let the frontend resolve that from a proper search result

### 8. Attachment schema still contains dead leftover API code

The attachments schema still has signs of an older unfinished upload design.

- `model_post_init(...): pass` in [backend/app/attachments/schemas.py](/home/svane/projects/cygnus/backend/app/attachments/schemas.py:21)
- `UploadInitResponse` in [backend/app/attachments/schemas.py](/home/svane/projects/cygnus/backend/app/attachments/schemas.py:31)

I did not find an active backend route or frontend consumer using `UploadInitResponse`.

Impact:
- low direct risk
- adds noise and makes the attachment module look half-transitioned

Recommendation:
- remove dead schema pieces if they are no longer part of the product direction

## Suggested priority order

1. Fix file issue-link route mismatches.
2. Fix create-issue attachments or remove the misleading UI.
3. Normalize the file upload response contract.
4. Resolve the folder move-to-root API ambiguity.
5. Align folder deletion UI copy with actual backend behavior.
6. Finish Files move UI and replace raw issue ID linking with a real picker.
