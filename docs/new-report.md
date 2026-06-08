# Codebase Audit Report

This is a broad static scan of the current snapshot of the codebase. It focuses on:

- real product bugs and broken contracts
- unfinished or half-implemented features
- dead code and unused dependencies
- tooling, test, and maintainability issues

Snapshot note: line numbers may drift if files are changing while this report is being read.

## Verification summary

Checks run during this pass:

- `uv run pytest backend/tests -q`
  - result: `130 passed`
- `uv run python -c "import app.main; print('backend import ok')"`
  - result: passed
- `uv run ruff check backend/app backend/tests`
  - result: failed with 19 issues
- `npm run lint`
  - result: failed with 2 errors and 32 warnings
- `npm test`
  - result: passed, but the test suite is almost entirely smoke-style import checks
- `npm run build`
  - result: passed, but the main JS bundle is still very large (`~1.52 MB` minified, `~412 KB` gzip)

## High-priority findings

### 1. Automation UI contains an unreachable trigger branch

The automation dialog renders configuration UI for `status_changed`, but that trigger is not actually selectable from the trigger dropdown.

- Trigger dropdown is generated from `TRIGGER_LABELS` in [frontend/src/pages/automation/AutomationPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/automation/AutomationPage.tsx:41)
- The unreachable branch is `triggerType === 'status_changed'` in [frontend/src/pages/automation/AutomationPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/automation/AutomationPage.tsx:281)
- Backend schemas still document `status_changed` as a valid example trigger in [backend/app/automation/schemas.py](/home/svane/projects/cygnus/backend/app/automation/schemas.py:8)

Impact:

- the frontend and backend do not agree on the trigger model
- part of the automation form is dead UI
- users cannot configure one of the backend-documented trigger types

Recommendation:

- either add `status_changed` to the frontend trigger options, or remove the dead branch and standardize on `issue_updated`

### 2. Notification digest support is still only a dead field, not a real feature

The notification preference model still stores `digest_enabled`, but the UI does not expose it and the worker only performs immediate sends.

- Frontend hook still carries `digest_enabled` in [frontend/src/hooks/useNotifications.ts](/home/svane/projects/cygnus/frontend/src/hooks/useNotifications.ts:29)
- Backend schemas and persistence still expose `digest_enabled` in [backend/app/notifications/schemas.py](/home/svane/projects/cygnus/backend/app/notifications/schemas.py:23) and [backend/app/notifications/service.py](/home/svane/projects/cygnus/backend/app/notifications/service.py:132)
- The notification preferences page only renders simple enabled/disabled checkboxes in [frontend/src/pages/settings/NotificationPrefsPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/settings/NotificationPrefsPage.tsx:67)
- The worker only polls and sends immediate email notifications in [backend/app/worker.py](/home/svane/projects/cygnus/backend/app/worker.py:21)

Impact:

- there is persisted product surface that has no finished behavior behind it
- future developers may assume digests exist because the field exists everywhere

Recommendation:

- either remove `digest_enabled` from the active contract for v1, or actually implement digest batching and UI controls

### 3. Frontend lint is failing on real code-smell patterns, not just cosmetics

There are at least two actual lint errors caused by expression-style side effects.

- In [frontend/src/components/filter/FilterBar.tsx](/home/svane/projects/cygnus/frontend/src/components/filter/FilterBar.tsx:67), `next.has(p) ? next.delete(p) : next.add(p)` is used only for side effects
- In [frontend/src/pages/backlog/BacklogPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/backlog/BacklogPage.tsx:618), `checked ? n.add(key) : n.delete(key)` has the same problem

Impact:

- lint stays red
- the code relies on terse expression tricks that are harder to read and easier to miss in review

Recommendation:

- replace both with explicit `if` statements and then re-run lint to flush out the remaining warning-only dead code

## Medium-priority findings

### 4. The frontend still has a large amount of genuine dead code residue

`npm run lint` is surfacing a wide spread of unused imports, unused values, and stale helpers. This is not one isolated file; it is repo-wide.

Confirmed examples:

- [frontend/src/components/auth/RegisterForm.tsx](/home/svane/projects/cygnus/frontend/src/components/auth/RegisterForm.tsx:11) has an unused `navigate`
- [frontend/src/components/issue/IssueCard.tsx](/home/svane/projects/cygnus/frontend/src/components/issue/IssueCard.tsx:6) imports `AvatarImage` but never renders it
- [frontend/src/pages/notifications/NotificationsPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/notifications/NotificationsPage.tsx:106) computes `isLoading` and `displayNotifications` but never uses them
- [frontend/src/pages/workspace/MyWorkPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/workspace/MyWorkPage.tsx:157) accepts `workspaceSlug` in `ProjectGroup` props but never uses it
- [frontend/src/components/layout/Sidebar.tsx](/home/svane/projects/cygnus/frontend/src/components/layout/Sidebar.tsx:14) still imports icons and avatar components that are not used

Impact:

- harder to tell which code paths are real and which are leftovers
- more lint noise means real problems are easier to miss

Recommendation:

- do a dedicated lint cleanup pass and treat warnings as work, not as background noise

### 5. `ProjectTimelinePage` contains clearly dead helper code

The page currently contains at least one fully dead helper and one partially dead API shape.

- `TodayLine` is defined in [frontend/src/pages/workspace/ProjectTimelinePage.tsx](/home/svane/projects/cygnus/frontend/src/pages/workspace/ProjectTimelinePage.tsx:353) and is not called anywhere
- `MonthHeader` accepts `viewStart` in [frontend/src/pages/workspace/ProjectTimelinePage.tsx](/home/svane/projects/cygnus/frontend/src/pages/workspace/ProjectTimelinePage.tsx:194), but the prop is never used
- The actual today-line rendering has been inlined separately in [frontend/src/pages/workspace/ProjectTimelinePage.tsx](/home/svane/projects/cygnus/frontend/src/pages/workspace/ProjectTimelinePage.tsx:306)

Impact:

- this is a textbook sign of incomplete refactoring
- the file now has two competing approaches for the same UI concept

Recommendation:

- remove the dead helper and tighten the component props to the data actually used

### 6. The Files feature is much better wired now, but it still has some unfinished UX-level engineering surfaces

The core Files flow is much more complete than earlier passes, but some implementation residue remains.

Examples:

- [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:24) still imports `ExternalLink` but does not use it
- [frontend/src/pages/files/FilesPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/files/FilesPage.tsx:192) has a `useEffect` dependency warning around `file`
- [frontend/src/hooks/useProjectFiles.ts](/home/svane/projects/cygnus/frontend/src/hooks/useProjectFiles.ts:109) uses `placeholderData`, which is fine, but the surrounding hook set still looks like it went through active contract changes recently

Impact:

- nothing here looks catastrophic now, but the Files module still reads as actively settling rather than fully cleaned up

Recommendation:

- do a stabilization pass on Files after the bigger lint cleanup

### 7. The create-issue modal’s dynamic import is now basically a dead optimization

The create-issue modal dynamically imports `api` before uploading attachments:

- [frontend/src/components/issue/CreateIssueModal.tsx](/home/svane/projects/cygnus/frontend/src/components/issue/CreateIssueModal.tsx:112)

But the build output shows `api.ts` is already statically imported throughout the application and therefore is not getting meaningfully split:

- build warning references `frontend/src/lib/api.ts` being both dynamically and statically imported

Impact:

- the dynamic import adds indirection without producing the chunk-splitting benefit it appears to be aiming for

Recommendation:

- either import `api` normally in this file, or restructure the app if real lazy-loading is desired

### 8. Frontend tests are technically passing, but they are still almost all smoke tests

The entire frontend test suite is currently one file of import checks:

- [frontend/src/test/smoke.test.tsx](/home/svane/projects/cygnus/frontend/src/test/smoke.test.tsx:1)

These tests mostly verify:

- module exports exist
- modules can be imported

They do not meaningfully test:

- issue creation/editing behavior
- Files flows
- notification preferences
- board drag/drop
- calendar/timesheet interactions

Impact:

- test status is green, but product confidence is much lower than the green signal suggests

Recommendation:

- keep the smoke file if you want, but add real behavioral tests around the current product-critical flows

### 9. The production frontend bundle is still too large

`npm run build` passed, but Vite reported:

- `dist/assets/index-*.js` at roughly `1.52 MB` minified

It also warned that:

- `authStore.ts` and `api.ts` are both dynamically and statically imported, so current dynamic imports are not yielding chunk separation

Impact:

- slower initial load
- harder future optimization work
- dead or duplicate code becomes more expensive

Recommendation:

- defer devtools from production
- remove dead dependencies and imports
- split heavy route surfaces intentionally

## Low-priority findings

### 10. The Tiptap dependency set appears to be entirely unused

The frontend package still ships multiple Tiptap dependencies:

- [frontend/package.json](/home/svane/projects/cygnus/frontend/package.json:33)

But a repo-wide search of `frontend/src` did not turn up real Tiptap usage such as:

- `useEditor`
- `EditorContent`
- `StarterKit`
- `@tiptap/react`
- `@tiptap/extension-placeholder`
- `@tiptap/extension-mention`

Impact:

- dead dependency weight
- more install time and bundle-analysis noise

Recommendation:

- remove the Tiptap packages if the editor migration is no longer planned

### 11. Backend lint is also showing dead imports and refactor residue

Backend tests pass, but `ruff` still reports obvious cleanup leftovers.

Confirmed examples from the current run:

- unused `NotFoundError` import in [backend/app/files/router.py](/home/svane/projects/cygnus/backend/app/files/router.py:12)
- unused `traceback` import in [backend/app/main.py](/home/svane/projects/cygnus/backend/app/main.py:2)
- import ordering and formatting issues in [backend/app/files/schemas.py](/home/svane/projects/cygnus/backend/app/files/schemas.py:1), [backend/app/files/service.py](/home/svane/projects/cygnus/backend/app/files/service.py:1), and [backend/app/main.py](/home/svane/projects/cygnus/backend/app/main.py:76)

Impact:

- backend code quality is better than the frontend right now, but still not clean enough to trust lint as a high-signal tool

Recommendation:

- fix the low-cost ruff issues so future failures represent real regressions

### 12. Several service layers still swallow exceptions silently

There are still places where failures are intentionally ignored with `pass`.

Examples:

- [backend/app/attachments/service.py](/home/svane/projects/cygnus/backend/app/attachments/service.py:30)
- [backend/app/comments/service.py](/home/svane/projects/cygnus/backend/app/comments/service.py:49)
- [backend/app/middleware/auth.py](/home/svane/projects/cygnus/backend/app/middleware/auth.py:120)

Not all of these are wrong, but they do make failures harder to trace.

Impact:

- operational debugging gets harder
- partial failures can disappear into the background

Recommendation:

- keep silent failure only where it is deliberate and harmless; otherwise log at debug/warn level

## Suggested next cleanup order

1. Fix the two frontend lint errors so the lint pipeline is usable.
2. Remove dead UI/code paths in automation, notifications, and project timeline.
3. Do a repo-wide unused import/unused variable cleanup pass.
4. Decide whether `digest_enabled` is a real feature or dead schema.
5. Remove unused Tiptap dependencies if that editor work is not coming back soon.
6. Add a second tier of real frontend tests for Files, issue creation, notifications, and one board flow.

## Good news

A few previously broken areas are clearly improved in the current snapshot:

- create-issue attachments are now uploaded after issue creation
- Files issue-link routes are aligned again
- folder deletion copy now matches backend behavior
- backend tests are in solid shape and still passing

That means this repo has moved from “large functional gaps” toward “stabilization and cleanup debt,” which is a much better place to be.
