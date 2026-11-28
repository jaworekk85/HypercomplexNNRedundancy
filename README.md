# HypercomplexNNRedundancy

Research on redundancy, grouping and structural compression of quaternion neural
networks, with real-valued and PHM controls. The intended venue is IJCNN 2027;
scientific significance and novelty must be supported by evidence.

- [Current state and next action](docs/CURRENT.md)
- [Research plan](docs/PLAN_IJCNN2027.md)
- [Experiment reports and review follow-up](docs/RESEARCH_STATUS.md)
- [Scientific scope](PROJECT.md), [literature](LITERATURE.md), [canonical bibliography](references.bib)
- [Manuscript PDF](paper/draft.pdf), [LaTeX and build instructions](paper/README.md)
- [Contribution matrix](docs/PAPER_CONTRIBUTION_2026-11-28.md), [critical review](docs/PAPER_CRITICAL_REVIEW_2026-11-28.md)
- [Publication strategy](docs/PUBLICATION_STRATEGY.md), [agent rules](AGENTS.md)

## Status: 2026-11-28

The 30-epoch repair, matched-size component-versus-unit selection and exact
compact scratch studies are complete. They do not establish a consistently
better pruning method or general quaternion superiority. The current six-page
paper is a research checkpoint; the critical review recommends selecting a
more discriminating scientific hypothesis before final test evaluation.
No training or automatic experiment queue is active. Official test is unopened.

## Working environment

Use the existing Windows CUDA environment:

```powershell
.venv-cuda/Scripts/python.exe --version
.venv-cuda/Scripts/python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
powershell -NoProfile -ExecutionPolicy Bypass -File paper/build.ps1
```

Registered studies record their own versions, seeds, checks and commands.
Read their protocols before reproduction. Preserve frozen numerical sources,
configurations, data splits and local checkpoints; add new modules for new work.
Generated weights/data and local environments are intentionally ignored by Git.
Full reports retain failed checks and negative results. Historical launch records
are evidence of past runs, not instructions to restart a completed queue.
