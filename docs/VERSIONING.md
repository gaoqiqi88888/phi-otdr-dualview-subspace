# Version policy

- `main`: verified core implementation. Keep routine changes on a topic branch until checks pass.
- `v0.1.0`: initial packaged core implementation, with migration verification and manuscript-linked reference metrics. This is not a journal acceptance or final publication marker.
- Use a new commit for each coherent change and record scientific consequences in `CHANGELOG.md`.
- Never move an existing version tag to different code. If results or numerical conventions change, create a new version and retain the prior version's receipts.
- Record the tag and commit in the manuscript's code-availability statement at submission. The repository is now public; the underlying private dataset is not included.
- Before granting general open-source reuse rights, choose a licence and update citation metadata as needed. Public visibility alone is not an open-source licence. A Git tag is not a permanent archival DOI; a later archive deposit can provide one.

Typical workflow:

```sh
git switch -c fix/descriptive-change
# Edit and verify.
python -m unittest discover -s tests -v
python tools/verify_results.py
git add <reviewed-files>
git commit -m "Describe the verified change"
git push -u origin fix/descriptive-change
```

Never commit private data, credentials or local paths. `local/`, `data/`, `cache/`, `weights/` and `outputs/` are ignored. The remote repository and local Git history complement existing paper/experiment backups; they do not replace private-data backups.
