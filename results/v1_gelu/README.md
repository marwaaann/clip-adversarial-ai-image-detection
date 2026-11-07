# v1_gelu -- the superseded results

Everything in this folder was produced with `CLIP_ARCH = "ViT-B-32"`.

That architecture string makes open_clip build the CLIP vision tower with plain
`nn.GELU`, but the `pretrained="openai"` weights were trained with **QuickGELU**.
open_clip prints a warning about it; the model still runs and still learns, but it
is not the model OpenAI released. The correct string is `"ViT-B-32-quickgelu"`.

The whole pipeline was rerun with the correct activation, and the numbers in
`results/` are the corrected ones. These files are kept only so the two versions can
be compared. They are **not** the project's results and should not be quoted.

These results are archived in `results/v1_gelu/` (this folder). The code that
produced them differed from the current code only in the architecture string above.

Three large files here are not in git (`clip_features.npz`, `clip_adv_images.pt`,
`clip_adv_bpda.pt`), the same ones that are not in git for the live results.

`demo_images/` is a copy of the repository's `demo_images/` as it was then.
