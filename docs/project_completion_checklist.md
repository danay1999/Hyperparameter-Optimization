# Project completion review

Reviewed against `midterm_report_guidelines.md` and `midterm_project_proposal_rubric.md` on November 1, 2026. These are the available midterm requirements; no separate final-presentation rubric was found in the repository.

## Completed

- All 1,530 planned main-cohort optimization runs and 2,040 budget summaries are available.
- All 510 matched comparisons contain all four optimizers; all 102 panels contain five seeds.
- All three notebooks were executed; notebook 03 exports 255 trajectory panels and the full result tables.
- The timing audit and report use the November 1 snapshot: 176.06 recorded search hours overall, 147.08 in the main cohort.
- Four panels pass the statistical-readiness checks. Only SVM at budget 25 passes Holm correction; Nemenyi comparisons favor TPE over grid and random search in that panel.
- The report includes introduction, related work, methodology, experiments/results, timeline, confirmed team assignments, and 11 references.
- The cover follows the user's requested contents: project title, course, team name, and members only.
- The report uses 12-point body text and double spacing. The rubric allows more than its suggested 2–3 pages when needed; the report is substantially longer because it includes the results and reproducibility material.

## Convergence review

The audit inventory is in `results/diagnostics/convergence/flagged_summaries.csv` and `inventory.json`. There are 65 flagged summaries from 53 runs, representing 50 distinct selected configurations. All 65 have selected-trial warnings; 49 also have refit warnings. These counts overlap and must not be added as independent failures.

- Superconductivity: 61 summaries, 47 distinct selected configurations; 49 refit warnings.
- Credit Default Small: 4 summaries, 3 distinct selected configurations; no refit warnings.
- The warning-free sensitivity analysis removes 24 of the 190 linear-model matched groups. TPE remains the descriptive leader at both budgets in that reduced subset, but the subset does not satisfy the full planned design.
- One Superconductivity Base grid configuration (seed 1) was checked at 200,000 iterations: all folds and the refit converged; CV RMSE changed from 17.58043704 to 17.58043420.
- One Credit Default Small grid configuration (seed 5) was checked at 50,000 and 200,000 iterations. One fold still warned at both caps. CV AUC changed from 0.71666177 to 0.71708086 at 200,000 iterations; the refit converged.

These are fixed-configuration diagnostics, not new searches. They did not evaluate the test set or replace primary files. The two examples do not establish that all 50 configurations would behave similarly. Retain the original convergence flags and defer the two linear-model formal tests. Do not relax tolerance or discard inconvenient runs merely to obtain a test result. More diagnostic refits could assess the remaining configurations, but would still not replay adaptive candidate selection under a changed solver protocol.

The historical Bioresponse LightGBM worker-warning run was also checked: it is complete, has 100 finite trial scores and both budget summaries, and has no selected-trial/refit convergence flags. This confirms saved completion, not the cause of the worker warning or absence of a memory leak.

## Remaining decisions and deliverables

1. **Convergence:** decide whether the documented limitation is sufficient for the final submission or whether a separately specified solver experiment is needed. A blanket iteration increase is not a demonstrated fix for Credit Default.
2. **LightGBM:** retain the implemented-search comparison and its explicit tree-count/grid-coverage limitation, or define a separate controlled comparison. The existing ranks cannot be attributed to optimizer choice alone.
3. **Final manuscript review:** check wording and citations against the course requirements. Related work already discusses more than five articles. Preserve the qualified claims, team roles, and five-seed explanation.
4. **Presentation:** prepare the slides, assign speaking sections among Ecil, Danay, and Dilek, and rehearse. Suggested sequence: question; experiment design; ranks versus raw scores; budget effects; runtime; noise/sample-size results; statistical evidence and limitations; conclusions.
5. **Submission:** deliver one group PDF with the required cover and any other files the instructor requests. Check for final-course instructions beyond the midterm documents before submission.

No further runs are needed to complete the original five-seed matrix. Any new experiment should have its own declared protocol and evidence files; it should not silently replace the completed primary cohort.
