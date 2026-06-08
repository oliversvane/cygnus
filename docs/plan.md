<proposed_plan>
# Implement Project Files Library For Internal Consultant Use

## Summary
Add a dedicated project-level `Files` area so teams can store and organize project documents that do not belong to a single issue. This is meant for an internal consultant company workflow: briefs, contracts, meeting notes, design exports, research docs, handoff files, and general project assets.

The existing app already supports `issue attachments`. Do not replace that system in this phase. Instead, add a separate `project files` system that is linkable to issues.

This feature exists for three reasons:
- consultants need a shared project document space outside task/bug issues
- important files need structure, discoverability, and history
- issue attachments are too narrow for reusable project-wide assets

## Product Intent
The new feature should behave like a lightweight internal document library inside each project.

Key product goals:
- users can upload and organize files at the project level
- files are searchable and easy to browse
- files can be linked to issues without duplication
- files support version history
- permissions follow existing project/workspace roles
- issue attachments continue to work unchanged

This is `internal-only` v1:
- no client portal
- no approval workflow
- no publishing flow
- no folder-level ACLs
- no OCR or full-text document indexing
- no check-in/check-out
- no recycle bin

## Existing System Constraints
Claude Code should preserve these current patterns:
- backend: FastAPI + asyncpg
- auth/permissions: workspace + project access via `ProjectAccess` / `require_project_access` / `require_project_write` / `require_project_config`
- storage: Supabase Storage with signed download URLs
- frontend: React + TanStack Query + existing project route structure
- current attachment system:
  - issue-scoped only
  - stored in `attachments`
  - uploaded via backend to Supabase Storage
  - listed inside `IssueDetailPanel`

Important constraint:
- do not retrofit the current `attachments` table into the new project file library
- do not break existing issue attachment APIs or UI

## Feature Set To Implement

### 1. Project Files Page
Add a new project route and sidebar item:
- route: `/ws/:workspaceSlug/:projectKey/files`
- nav label: `Files`

Goal:
- give each project a shared home for project-wide files

How it should work:
- open at project root by default
- main layout includes:
  - folder tree/sidebar
  - breadcrumb for current folder
  - file/folder list
  - upload button
  - drag/drop upload target
  - search bar
  - sort control
  - file detail drawer/panel
- list view should show both folders and files for the current folder
- search should be project-wide, not limited to current folder
- search results should display file path/breadcrumb context
- page header should show simple storage summary:
  - total files
  - total storage used

### 2. Folder System
Add project-level folders with nesting.

Goal:
- allow consultants to organize material by workstream, client docs, handoff assets, design, legal, etc.

How it should work:
- unlimited nesting is allowed
- root folder is implicit; do not create a visible fake root DB row
- folder operations:
  - create folder
  - rename folder
  - move folder to another folder or root
  - delete folder
- v1 delete rule:
  - only empty folders can be deleted
  - no recursive delete
- folder tree should update immediately after mutations
- moving a folder only changes metadata, not underlying storage object paths

### 3. Project File Model
Create a separate file system from issue attachments.

Goal:
- support reusable project files without forcing everything into issue context

Recommended database model:
- `project_file_folders`
  - `id`
  - `project_id`
  - `parent_id nullable`
  - `name`
  - `created_by`
  - `created_at`
  - `updated_at`
- `project_files`
  - logical file record
  - `id`
  - `project_id`
  - `folder_id nullable`
  - `name`
  - `description nullable`
  - `owner_id`
  - `current_version_id nullable`
  - `created_at`
  - `updated_at`
- `project_file_versions`
  - immutable binary versions
  - `id`
  - `file_id`
  - `version_number`
  - `storage_path`
  - `mime_type`
  - `size_bytes`
  - `version_note nullable`
  - `uploaded_by`
  - `created_at`
- `project_file_issue_links`
  - `file_id`
  - `issue_id`
  - unique composite key

Important design rule:
- storage objects should be keyed by stable IDs, not by folder path
- renaming or moving files/folders must not require object-copy operations in storage

Recommended storage path pattern:
- `<workspace_id>/<project_id>/project-files/<file_id>/<version_number>/<uuid>_<safe_name>`

### 4. Uploading Files
Add upload support at the project level.

Goal:
- make the Files area usable as a real working library, not just metadata

How it should work:
- upload into current folder
- support both:
  - upload button
  - drag/drop into page
- support multiple files in one action
- each uploaded file creates:
  - one `project_files` row
  - one `project_file_versions` row with `version_number = 1`
- sanitize original filename before display/storage use
- store actual binary in a dedicated Supabase bucket for project files
- return metadata plus signed download URL for the current version

Do not:
- auto-version by filename collision
- merge uploads automatically based on same name
- convert issue attachments into project files during upload

### 5. Version History
Add explicit file versioning.

Goal:
- consultants often replace specs, exports, and deliverables; older versions must remain recoverable

How it should work:
- `New version` is an explicit action on an existing project file
- uploading a new version:
  - creates a new `project_file_versions` row
  - increments `version_number`
  - updates `project_files.current_version_id`
- file metadata stays attached to the logical file:
  - folder
  - description
  - issue links
  - owner
- version history UI should show:
  - version number
  - uploaded by
  - uploaded at
  - size
  - version note
- old versions remain downloadable
- old versions are immutable

V1 deletion rules:
- do not support deleting a single historical version
- deleting a file deletes the logical file and all versions after confirmation

### 6. File Metadata And Detail View
Add a file detail drawer/panel.

Goal:
- make files understandable and manageable without leaving the page

How it should work:
- clicking a file opens details
- show:
  - name
  - description
  - current version
  - folder location
  - file size
  - mime type
  - owner
  - created/updated timestamps
  - linked issues
  - version history
- editable fields in v1:
  - file name
  - description
  - folder location
- file detail should include actions:
  - download current version
  - upload new version
  - download an old version
  - delete file
  - link/unlink issues

### 7. Search And Sorting
Add basic search and structured browsing.

Goal:
- project libraries become useless quickly without discovery tools

Search behavior:
- project-wide search
- match against:
  - file name
  - description
  - file extension
  - version notes
- search should return logical files, not separate rows per version
- search result should use current version metadata for list display
- search result should show folder path

Sorting behavior:
- support at least:
  - updated desc default
  - name asc
  - created desc
  - size desc
- sorting applies to current folder browse and search results

### 8. Preview Support
Add lightweight previews for common internal file types.

Goal:
- reduce download friction for common review flows

V1 preview support:
- images
- PDFs
- plain text / code-like text files

Fallback:
- unsupported file types show metadata and download action only

Implementation expectation:
- preview current version only
- version history can still download old versions even if no inline preview

### 9. Issue Linking
Add project-file-to-issue linking without unifying systems.

Goal:
- let teams reference reusable project docs from tasks/bugs while keeping files centralized

How it should work:
- add `Project files` section in issue detail panel
- from issue detail:
  - view files linked to issue
  - open linked file
  - unlink file
  - open searchable picker to link an existing project file
- from file detail:
  - show linked issues
  - link to one or more issues
  - unlink issues
- linking only creates metadata association
- no duplicate uploads
- no copying bytes
- no automatic conversion between issue attachments and project files

Important distinction:
- issue attachments remain lightweight, issue-scoped
- project files are reusable, versioned, foldered assets

### 10. Permissions
Use existing project/workspace roles.

Goal:
- keep governance consistent with the rest of the product

Rules:
- project `viewer`
  - can browse folders
  - can search
  - can preview supported files
  - can download
  - cannot upload or mutate
- non-viewer project members
  - can upload files
  - can create folders
  - can link/unlink files to issues
- file owner OR project lead OR workspace admin/owner
  - can rename file
  - can move file
  - can edit description
  - can upload new version
  - can delete file
- folder creator OR project lead OR workspace admin/owner
  - can rename folder
  - can move folder
  - can delete folder

Important implementation detail:
- do not introduce folder-level ACLs
- project membership governs access to all project files

## API Plan

### New endpoints
Add a new router namespace:
- `/workspaces/{workspace_slug}/projects/{project_key}/files`

Recommended endpoints:
- `GET /files`
  - query params:
    - `folder_id optional`
    - `q optional`
    - `sort optional`
  - returns:
    - current folder metadata
    - breadcrumb
    - child folders
    - files in folder or search results
    - summary totals
- `POST /files/folders`
  - create folder
- `PATCH /files/folders/{folder_id}`
  - rename or move folder
- `DELETE /files/folders/{folder_id}`
  - only if empty
- `POST /files`
  - multipart upload
  - upload one or more files into current/root folder
- `GET /files/{file_id}`
  - returns full metadata, current version, linked issues, version history
- `PATCH /files/{file_id}`
  - rename, move, description update
- `POST /files/{file_id}/versions`
  - multipart upload for a new version
  - optional `version_note`
- `DELETE /files/{file_id}`
- `POST /files/{file_id}/links/issues`
  - body includes `issue_id`
- `DELETE /files/{file_id}/links/issues/{issue_id}`

Response shape guidelines:
- file list items should expose current version info directly
- file detail should include a separate `versions` array
- include signed download URL for current version in list/detail
- include signed download URL for each historical version in detail response

## Backend Implementation Guidance

### Routing and service structure
Recommended modules:
- `backend/app/files/router.py`
- `backend/app/files/service.py`
- `backend/app/files/schemas.py`

Pattern to follow:
- mirror current backend structure used by `attachments`, `roadmap`, and `timesheets`
- route handlers should resolve project access through existing dependencies
- service layer should own SQL and Supabase Storage interactions

### Permissions
Recommended dependency usage:
- read/list/detail/download metadata: `require_project_access`
- upload/create/link: `require_project_write`
- mutation ownership checks inside service layer for file/folder owner cases
- lead/admin override logic should match current project governance style

### Storage handling
Recommended approach:
- create a separate config entry and bucket name for project files
- keep signed URL generation similar to attachments
- do not reuse attachment bucket by default
- do not store public URLs
- store only storage path + metadata in DB

### SQL / schema rules
Important DB constraints:
- unique folder name per parent within a project
- unique logical file name per folder within a project
- unique version number per file
- unique issue link per `(file_id, issue_id)`
- folder parent must belong to same project
- file folder must belong to same project
- file current version must belong to same file

Deletion behavior:
- deleting a file removes all version rows and issue links
- deleting a folder only allowed when it has no child folders and no files

### Activity / audit
Recommended:
- add activity log events for:
  - file uploaded
  - file version uploaded
  - file renamed
  - file moved
  - file linked to issue
  - file deleted
- this should use the same general activity/audit direction as the rest of the product

## Frontend Implementation Guidance

### New page
Recommended page:
- `frontend/src/pages/files/FilesPage.tsx`

Page responsibilities:
- load current folder or search results
- render folder tree
- render breadcrumb
- render file table
- support drag/drop upload
- support open detail drawer
- handle folder creation / rename / move / delete
- handle file upload / move / rename / delete / version upload

### New hooks
Recommended hooks:
- `useProjectFiles`
- `useProjectFile`
- `useCreateFolder`
- `useUpdateFolder`
- `useDeleteFolder`
- `useUploadProjectFiles`
- `useUpdateProjectFile`
- `useDeleteProjectFile`
- `useUploadProjectFileVersion`
- `useLinkProjectFileToIssue`
- `useUnlinkProjectFileFromIssue`

Query key shape should follow existing app conventions:
- `['workspace', workspaceSlug, 'project', projectKey, 'files', ...]`

### Routing / navigation
Add:
- route in `App.tsx`
- sidebar entry in project nav

Recommended nav order:
- after `Issues` or after `Calendar`
- keep it visible as a core project surface

### Issue detail integration
Update `IssueDetailPanel`:
- keep current `Attachments` block unchanged
- add a new `Project files` block
- add link picker modal or popover
- show linked project files with open/unlink actions

## UX / Behavior Defaults
Use these defaults unless there is a strong implementation reason not to:
- default sort: `updated_desc`
- file uploads land in current folder
- search searches the whole project
- files open detail panel on click
- folders open into that folder on click
- download action always targets current version unless a historical version row is selected
- multi-file upload creates one logical file per selected file
- empty folder delete only
- no bulk actions in v1
- no inline file editing in table row
- no rich document editor in v1

## Why Each Feature Exists

- `Files page`
  - because project-wide documents need a home outside issue records
- `Folders`
  - because consultant teams naturally organize by workstream/client/doc type
- `Separate file model`
  - because issue attachments and reusable project assets have different lifecycles
- `Version history`
  - because consultant deliverables and specs change repeatedly and older copies matter
- `Search`
  - because file libraries fail without discoverability
- `Preview`
  - because common internal review should not require constant downloads
- `Issue linking`
  - because important project docs need to be referenced from execution work
- `Role-aware permissions`
  - because project libraries need governance without inventing a second permission system

## Test Cases

### Backend
- viewer can list/search/detail/download but cannot upload or mutate
- member can upload file and create folder
- member cannot rename/move/delete another user’s file
- lead/admin can manage any file/folder in project
- folder delete fails when folder has child folders
- folder delete fails when folder contains files
- file upload creates version 1 and sets current version
- new version increments version number and updates current version
- historical versions remain downloadable
- file move does not alter historical version identity
- issue link creation only works for issues in same project
- duplicate issue link is rejected or treated idempotently
- signed download URLs are generated for current and historical versions

### Frontend
- Files route loads from project nav
- folder tree and breadcrumb stay in sync after navigation
- drag/drop and button upload both work
- search returns project-wide results
- file detail shows version history and linked issues
- new version upload updates detail and list views
- issue detail can link/unlink project files
- existing issue attachments still function unchanged

### Regression
- existing issue attachment upload/list/delete still works
- existing Supabase storage usage for issue attachments is unaffected
- project access rules for non-file features remain unchanged

## Recommended Implementation Order
1. Add DB schema and storage bucket support for project files
2. Add backend file/folder CRUD and list/detail APIs
3. Add file version upload flow
4. Add Files page and navigation
5. Add issue linking in both file detail and issue detail panel
6. Add preview support
7. Add activity/audit events
8. Add test coverage and regression checks

## Assumptions
- this is for internal company use only
- issue attachments remain as-is
- project files are a new parallel system
- project files use a separate storage bucket
- version history is required in v1
- governance is writer-friendly: non-viewers can upload, while owners/leads/admins manage lifecycle-sensitive actions
</proposed_plan>