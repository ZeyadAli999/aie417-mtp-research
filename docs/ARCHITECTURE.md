# Phase 1 architecture

`mtp.data` groups WikiText rows at level-one titles, preserves intra-article text, tokenizes with the pinned DistilGPT2 tokenizer, and appends one EOS per article. Fixed nonoverlapping windows stay within articles. Each tail is right-padded with the EOS ID. The actual window length drives the attention mask, so an inserted EOS inside that length remains a valid token. Windows do not carry context across their boundaries. If EOS starts a new window, it is a real input token but has no in-window preceding position and cannot be predicted in that window.

`mtp.model` applies the existing tied vocabulary projection to the causal trunk state for Head 1 at horizon +1. MTP maps the same state through an independent bias-free 768×768 matrix and reuses the vocabulary projection for Head 2 at horizon +2. NTP has 81,912,576 trainable parameters. The second matrix adds 589,824, for 82,502,400 in MTP.

Each horizon uses cross-entropy summed over valid targets and divided by that horizon's valid target count. Padding anywhere from source through target invalidates the target. A head with no valid targets contributes zero loss and zero gradient. The MTP objective is `L1 + lambda_aux * L2`, with `lambda_aux = 0.5` by default. Hugging Face receives input IDs and attention masks only, so target alignment is applied once by this project.

The shared causal trunk and separate future horizons follow [Gloeckle et al. (2024)](https://arxiv.org/abs/2404.19737). Their heads use dedicated transformer layers above the shared trunk. Our lightweight linear second head, pretrained fine-tuning setup, and weighted objective make this a simplified baseline.
