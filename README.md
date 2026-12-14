# Pick It Up · Where does π0.5 store an instruction?

Changing the instruction can change which object a robot picks up. In a frozen π0.5 policy, the instruction remained readable from text tokens, but editing the **image tokens** had a much stronger effect on the robot’s actions.

[Interactive report](https://stevenybuilder.github.io/pick-it-up/) · [Video](media/videos/state-confirmation/combined.mp4) · [Methods](Research%20Direction.md) · [Results audit](numbers%20audit.md)

![The same LIBERO scene with conflicting and correct instructions, followed by late and early image-token edits](media/videos/state-confirmation/combined.gif)

## The intervention

At each replan, the policy saw the current scene under two conflicting instructions. I copied the image-token keys and values from the alternate instruction into the running policy’s PaliGemma backbone. Both edits covered all 512 image positions and six layers. No actions were copied.

| LIBERO Object trials | Late layers 12–17 | Early layers 0–5 |
| --- | ---: | ---: |
| [Pilot](docs/FINDINGS-pi05-mechanism-guided-instruction-repair-2026-08-31.md) | 10 / 10 | 0 / 10 |
| [Confirmation](docs/FINDINGS-pi05-mechanism-guided-instruction-repair-2026-08-31.md) | 18 / 20 | 0 / 20 |
| [New starting states](docs/FINDINGS-pi05-state-repair-side-effects-2026-09-04.md) | 9 / 10 | 0 / 10 |
| **Alternate task completed** | **37 / 40** | **0 / 40** |

The total pools three runs on two instruction pairs with one checkpoint. Completing the task did not always mean touching the intended object first. Smaller edits failed to reproduce the full effect.

[Figures and data](figures/README.md) · [Public files](PUBLIC-ARCHIVE.md) · [Provenance](PROVENANCE.md)

Verify the snapshot with `sha256sum -c PUBLIC-SHA256SUMS`.
