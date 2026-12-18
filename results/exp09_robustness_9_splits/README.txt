Trial3H_Robustness_9TestSplits

The same models tested on 9 different sets of unseen reciters (the original test set plus 8 more, each with one male and one female reciter).
It shows that the ranking of the models is not luck of two reciters.

results/wer_by_split_seed42.csv     WER of every setting on every test set
results/paired_comparisons.csv      the main comparisons with 95% ranges (bootstrap) and how many of the 9 tests each model won
results/lr_choice_validation_loss.csv   learning-rate choice on validation loss
plots/  the two summary charts
