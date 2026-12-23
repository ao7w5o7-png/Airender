# 0002: Agents integrate on `crew/main`; people move `main`

Agents' work merges into the integration branch `crew/main`, through a gate and a review, by the
integrator's `crew merge`. No agent commits to, merges into or pushes `main`, and no agent pushes at all.
A person looks at `crew/main` and moves `main` when they choose to; publishing is theirs alone.

The same holds in every repository of the crew, with that repository's own integration branch.

This is about the crew's agents. A person's own session, and the helpers it leads, work on a branch of their own,
without `crew merge`; what they made goes onto `main` when that person says so.
