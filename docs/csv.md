# Read the analysis output

The analysis orders a score's encoded notes by successive deletion. Each CSV row describes one note in one trajectory and window.

| Column | Definition |
| --- | --- |
| `deletion_rank` | One-based position in the trajectory. A window of `N` notes has `N − 1` deletions. The remaining note is listed at position `N`. |
| `retention_score` | `(deletion_rank − 0.5) / N`. Scores lie between zero and one. Higher scores indicate that the policy kept the note longer. |
| `reconstruction_ce` | Negative log likelihood of the deleted note under the reconstruction model given the remaining notes at that step. The four token cross-entropies are summed in nats. The remaining note has an empty field. |

The four terms score relative onset in coarse and fine components, written pitch, and duration. The frozen model conditions pitch on the scored onset and duration on onset and pitch. CSV values report the resulting loss for the actual deleted note. Training uses position weights and a discount when computing its return.

The default seed is `337130` and the default is one sampled trajectory. `--paths 16` repeats the analysis under distinct random streams. The colored score averages retention scores for the chosen trajectories within each window. Each CSV row keeps its original position and loss. Long ranges automatically use overlapping windows and can give a source note several rows.

## Follow a row back to the score

`note-map.json` maps one-based data-row numbers to work, score, window, trajectory, and source note. The header is excluded from the row count. Source coordinates use part ordinal, staff, voice, physical measure ordinal, the printed measure label and the note's document-order ordinal in that measure. A merged tie uses its first source note's ID and lists the linked noteheads in `merged_from`. The normalized score ID prefixes the source note's ID. The map includes a checksum of the CSV bytes.

Run the [included example](first-run.md). With the default checkpoint, the first CSV data row is `1,0.05,8.24019146` in the tested CPU environment. In the note map, `csv_row: 1` points to part 1, staff 1, voice 1, and the third notated note in physical measure 2. The printed measure label is 1 because physical measure 1 is a pickup. Find that note in the score SVG. Its low retention score means it was removed early.

## Replay a run

`run.json` records the input digest, model, options, backend, and runtime version. Run `note-app rerun results/run.json --out repeat` in the same pinned Python CPU environment. For browser results, reopen the original score and use the model, seed, paths, and measure range in the browser run record.

In corpus statistics, treat repeated trajectories, overlapping windows and notes within a work as related observations. Retention scores refer to a reduction order. Reconstruction loss concerns the removed note under a partially retained score. IDyOM information content has its own prediction targets, context and units. [IDyOM output reference](https://github.com/mtpearce/idyom/wiki/IDyOM-Output)

The [analysis notebook](analysis.ipynb) joins the three columns to the note map, plots the trajectory and includes an illustrative model with a work-level random intercept.
