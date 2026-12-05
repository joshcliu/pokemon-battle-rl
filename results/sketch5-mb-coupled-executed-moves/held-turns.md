# Which decisions transfer to another fitting matchup?

The 80 native boards came from roster pairings excluded from the coupled-head fitting set. Each had at least two possible search-selected orders. The conditional final head could change a physical move on 30 of them. Stage one and stage two therefore had different numbers of opportunities. Each intervention changes one move and resumes the same sampled continuation policy.

| Decision on the held board | Weighted win-score change vs original, points [95%] |
|---|---:|
| Original shortlist and selector | +0.00 [+0.00, +0.00] |
| Separately fitted heads | +0.24 [-4.31, +5.90] |
| Joint proposer only | +0.24 [-4.31, +5.90] |
| Joint chooser only | +0.00 [+0.00, +0.00] |
| Coupled heads | +0.24 [-4.31, +5.90] |
| Choose shortlist on two draws; search plays | +0.49 [-4.74, +6.63] |
| Choose final order on two draws; fixed shortlist | -0.68 [-2.03, +0.00] |
| Choose both on two draws | +1.60 [-3.39, +7.50] |

The coupled-minus-separate estimate was +0.00 [+0.00, +0.00] points. The last three rules use two native endings to make a board-specific choice, then score it on the third ending. They measure repeatability of native outcomes. The actual policies use public features and one search.

[Fitting and full-game comparison](README.md) · [Held boards, choices and outcomes](held-turns.json)
