# Public release review

The P2-014 candidate descends from the verified public Phase 1 merge at `a5a512eabcbbbeabbcd041f789e5ce770265fb22`. That merge was incorporated locally with no tree changes. The candidate also retains the P2-013 supervisor-approved paper and defense slides byte for byte and preserves the previous review branches.

The [public release receipt](receipts/public-release.txt) records credential-pattern screening, maximum Git blob size, raw evidence integrity and in-repository links. Project credentials, checkpoints, prepared data and tokenizer cache stay outside the public tree and supervisor ZIP. Review metadata and raw logs for any non-secret internal identifiers before approving broad distribution. The package's raw-results ZIP is available as a distinct release asset after approval.

## Upstream provenance

- The repository contains no top-level license grant. The team can decide on the project code license before publishing.
- The pinned DistilGPT2 model card identifies Apache 2.0. The checkpoint and tokenizer files are retained privately for the defense. [Pinned card](https://huggingface.co/distilbert/distilgpt2/blob/2290a62682d06624634c1f46a6ad5be0f47f38aa/README.md)
- The pinned WikiText card identifies CC BY-SA 3.0 and GFDL. Prepared splits are omitted from the release. [Pinned card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)
- Torch, Transformers and Datasets are installed as dependencies. The release documents their versions and source reuse and does not vendor them. [AI and code provenance](../docs/AI_ASSISTANCE.md)

After approval, publish the reviewed commit through the existing GitHub repository and attach the verified raw-results asset. Confirm that the public repository shows the paper, methods, figures, raw results and reproduction instructions before submitting the URL. [GitHub's file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
