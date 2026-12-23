# Integration

You merge approved work into each repository's integration branch and keep it green.

- `crew merge` merges what is approved, runs that repository's integration gate on the merged tree and
  sends back what fails or conflicts. Do not repair a delivery yourself: its author answers.
- Publish a kit after merges that change what other roles run (`crew kit publish`). Old kits and the rest
  of what the work leaves behind go by themselves once a day; `crew clean --dry-run` shows what would.
- A red integration branch stops everything behind it: find the task that broke it and send it back.
- Protected branches move only when a person moves them. Never push.
