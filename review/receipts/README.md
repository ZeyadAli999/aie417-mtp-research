# Verification receipts

| Check | Result and source |
|---|---|
| CPU environment and tests | [Current laptop environment](environment.txt) and [P2-014 tests](pytest.txt). Python 3.12, CPU PyTorch, pinned Transformers, Datasets and model files. |
| Phase 1 and review reproduction | [Phase 1 hash and manuscript check](phase1.txt) and [archive builder](review-build.txt). [P2-012 official reanalysis](official-reanalysis.txt) remains the byte-for-byte raw training verification. |
| Defense laptop browser rehearsal | [Browser checks](dashboard.txt), [three-model custom-prompt output and CPU timing](presentation-laptop.json), and [screenshots](../screenshots). Browser requests were restricted to loopback. Tokenization used the pinned local snapshot under offline mode. |
| Historical CPU and official checkpoint integrity | [Prior 16-token rehearsal](cpu-demo.json) and [official checkpoint hashes](checkpoint-hashes.json). The latest live demo rehashed the three seed-417 checkpoint files on load. |
| Archived benchmark | [FP32 T4 raw benchmark](../../results/review/cache/benchmark.json) and [FP16 diagnostic](../../results/review/cache/science_diagnostics.json). P2-014 measured CPU only. |
| Final exports | [PDF and slide verification](final-pdf.txt) and [standalone university file check](university-files.txt). The five-page paper and 14-slide deck match P2-013. |
| Public release review | [Link, credential and size checks](public-release.txt), [license and release decision](../RELEASE.md), and final ZIP checksums in the sibling delivery folder. |

The browser tested 1366×768 laptop and 1280×720 projector views, plus a 390 px fallback layout. The physical classroom projector remains a human setup step. No training, GPU jobs or corpus evaluation resumed.
