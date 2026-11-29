# Kaggle XLM-R runtime: alternative feasibility

Checked 29 November 2026 against primary sources. **Scope clarified by the user:
training remains on the original Colab Google account; the current Kaggle account
is for submissions only.** No Kaggle training notebook or private dataset was uploaded.
See the [actual Colab preparation](../transformers/recovery/README.md).

Official CLI documentation supports requesting T4 x2, A100, L4, H100 and other
accelerators, but explicitly notes competition/admin restrictions. Request support
is not account eligibility or guaranteed allocation. Current CLI source marks P100
retired; fallback hardware can differ from the requested name. Always inspect the
actual device. [CLI accelerator documentation][1], [implementation][2].

Official Kaggle notebook documentation describes CPU/GPU sessions up to 12 hours
and 20 GB saved output in `/kaggle/working`; scratch outside saved output is not
durable. GPU documentation describes a 30-hour weekly allocation, sometimes higher.
These are published policies, not this account's current balance or entitlement.
Documentation pages were checked through indexed excerpts of the official pages,
not fully rendered pages. [Notebook specifications][3], [GPU quota][4].

A 6.262-GiB recovery point with optimizer needs careful storage accounting:
three full copies occupy about 20.17 decimal GB before other artifacts. Use
an attached private dataset for immutable inputs rather than keeping an archive,
an extracted original and replacement saves together in saved output.
`dataset_sources` declares attachments; dataset permissions are separate from
notebook privacy. [Metadata specification][5], [dataset documentation][6].

Colab `drive.mount` is not a portable Kaggle Drive login; its implementation checks
Colab infrastructure and uses its authorization messaging. Private Drive retrieval
elsewhere requires separate Google OAuth credentials/consent and the Drive media
API, or authorized staging through Colab. Never put credentials in a dataset or
notebook. [Official mount implementation][7], [Google media-download sample][8].

Kaggle's environment source and `transformers>=5.0.0` dependency do not establish
the deployed Python patch, exact torch/CUDA build or a matching transformers
version. The original experiment's full-state continuation requires observed
environment compatibility, not merely a similar image. [Environment source][9],
[requirements][10].

No authenticated quota/eligibility query, allocation, benchmark or resumption was
performed for Kaggle. Source inspections are pinned below; no performance or
successful recovery is promised.

[1]: https://github.com/Kaggle/kaggle-api/blob/09aeefa111fa702b91f923b7858289c7f1e47b7b/docs/kernels.md#L137-L171
[2]: https://github.com/Kaggle/kaggle-api/blob/09aeefa111fa702b91f923b7858289c7f1e47b7b/src/kaggle/api/kaggle_api_extended.py
[3]: https://www.kaggle.com/docs/notebooks
[4]: https://www.kaggle.com/docs/efficient-gpu-usage
[5]: https://github.com/Kaggle/kaggle-api/blob/09aeefa111fa702b91f923b7858289c7f1e47b7b/docs/kernels_metadata.md
[6]: https://www.kaggle.com/docs/datasets
[7]: https://github.com/googlecolab/colabtools/blob/61495ae0074b1e0cc8a3a970f55bae59ec4b4029/google/colab/drive.py#L103-L138
[8]: https://github.com/googleworkspace/python-samples/blob/main/drive/snippets/drive-v3/file_snippet/download_file.py
[9]: https://github.com/Kaggle/docker-python/blob/e1dbc17d22696985bdb211f21528cdaa04c319f5/Dockerfile.tmpl
[10]: https://github.com/Kaggle/docker-python/blob/e1dbc17d22696985bdb211f21528cdaa04c319f5/kaggle_requirements.txt#L139-L144
