# Suggested team work plan

This is a proposed division of future checks and improvements. It makes no claim about past authorship. Each member should make, test and commit their own real changes from their own account. Keep names, student codes and assigned roles in the private report copy.

| Member | Focus | Concrete contribution to verify and commit |
|---|---|---|
| 1 | Data quality | Extend the audit with a tested date or duration edge case. Check source integrity. |
| 2 | Driver context | Add a test with interleaved accounts and an overlap. Verify every eligible history statistic by hand. |
| 3 | Exploration | Review Q13 and add uncertainty estimates or coverage counts for each band. |
| 4 | Regression | Review Ridge and ordinary least squares, reproduce residuals and document errors by demand band. |
| 5 | Classification | Reconstruct the cutoff from validation predictions and test confusion counts. |
| 6 | Clustering | Audit profile names against centers and compare group stability across seeds. |
| 7 | Application | Add a useful input fixture, verify warnings and export the result. |
| 8 | Explainability | Verify exact logit recovery and check partial dependence under realistic ranges. |
| 9 | Drift and testing | Check the PSI bins and repeat the masking study with a recorded alternative seed. |
| 10 | Integration | Test a fresh checkout, update the report after verified changes and verify playback of the silent demo. |

For six people combine 1 with 9, 2 with 8, 3 with 10, and 5 with 7. For seven to nine people separate those pairs as needed.

## Review workflow

1. Pull the current main branch. Create a short feature branch for the specific task.
2. Make one coherent improvement. Run python -m pytest and any affected notebook. Review the staged diff for raw data, identifiers, personal paths and stale output.
3. Commit the checked files with a descriptive message. Open a pull request and ask a teammate to reproduce the evidence. Coordinate changes to notebooks and generated results to avoid conflicts.
4. Explain the change to the whole group. Everyone should be able to run the demo, describe the leakage boundary, interpret all three model tasks and discuss limitations.
5. Complete the cover and contributions in a private copy of the PDF, leave grades blank, and check the [silent demo](Demo.mp4) in the final ZIP.
