# Additional search comparisons

On the same 256 development games also evaluate the archived planner before its learned shortlist correction (nativefallencounter) and the previously frozen tournament-stat reply model (learnedspreadreply). The former retains the shared PPO move priors, value model and search. The latter uses learned stat profiles to predict opponent replies, with the original simulated physics. Use the existing policies and fixed historical weights; neither uses the outcomes of the new run for fitting or selection. Verify the spread wrapper in baseline mode against one archived ordinary-search transcript per opponent and checkpoint seed before interpreting its comparison. These two controls supplement the primary 374-board training comparison.

