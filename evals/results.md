# Eval results (2026-12-02)

Index: 33 pages, 278 chunks, embeddings `gemini-embedding-001@768`, top_k=6, out-of-scope threshold=0.6

| Metric | Vector only | Hybrid (vector + BM25, RRF) |
|---|---|---|
| Hit@1: right page ranked first | 85% (17/20) | 75% (15/20) |
| Hit@6: right page retrieved | 90% (18/20) | 95% (19/20) |
| MRR | 0.87 | 0.82 |
| Off-topic questions refused without calling the LLM | 2/2 | 2/2 |
| Generated answers that cite the expected page (first 8) | | 8/8 |

| Question | Rank (vector) | Rank (hybrid) | Best cosine |
|---|---|---|---|
| How do I migrate Jira issue fields to Forge without losing field data? | 1 | 1 | 0.834 |
| What does migratedFromConnect: true do for a custom field? | 1 | 1 | 0.756 |
| How do I move a Confluence macro from Connect to Forge? | 1 | 1 | 0.866 |
| How do workflow conditions, validators and post functions move to Forge? | 1 | 1 | 0.799 |
| How do I migrate Jira dashboard gadgets? | 1 | 2 | 0.821 |
| How do I keep Confluence custom content when moving to Forge? | 1 | 1 | 0.859 |
| How does the Connect clientKey relate to Forge installations? | 1 | 1 | 0.859 |
| Will old page module URLs from my Connect app still work? | 1 | 1 | 0.769 |
| Which Connect capabilities are not yet available in Forge? | 1 | 1 | 0.886 |
| What is the Forge equivalent of each Connect feature? | 1 | 1 | 0.833 |
| Can a Forge app keep calling my existing Connect backend server? | miss | 6 | 0.807 |
| What will site admins see when my app moves to Forge? | 1 | 2 | 0.760 |
| What changes for end users inside Jira when an app becomes Forge? | miss | miss | 0.758 |
| How do I list my migrated app on the Atlassian Marketplace? | 1 | 1 | 0.796 |
| How does app versioning differ between Connect and Forge? | 1 | 1 | 0.873 |
| What happens to private Connect apps at end of support? | 1 | 1 | 0.848 |
| How do I handle permission changes during migration? | 3 | 6 | 0.728 |
| How do I translate an internationalized Connect app into Forge? | 1 | 1 | 0.859 |
| What is the recommended folder structure for a combined Connect and Forge app? | 1 | 1 | 0.847 |
| How do I keep app user accounts when migrating? | 1 | 1 | 0.690 |
| What is the weather in Lahore today? | refused |  | 0.473 |
| Write me a poem about football. | refused |  | 0.478 |
