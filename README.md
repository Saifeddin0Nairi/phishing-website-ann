# Can a small neural network spot a phishing website?

Yes, about 94 times in 100. It reads 30 clues about a site, such as its address, its certificate and its age, and says whether the site is honest or a trap.

By Saif Eddin Nairi, final-year cybersecurity engineering student at EPI Sousse. A lab from my deep learning course, 2025/2026.

<img src="images/confusion_matrix.png" width="520" alt="Confusion matrix. 738 phishing sites caught, 46 let through, 35 honest sites blocked by mistake, 972 honest sites accepted.">

## What the results say

- **It catches 738 of the 784 phishing sites** in the test set and lets 46 through. It wrongly blocks 35 of the 1,007 honest sites. Accuracy is 95.5% and ROC-AUC is 0.991.
- **Part of that score is memory.** Many sites in this data give exactly the same 30 answers, so 1,037 of the 1,791 test rows also occur in the training rows. On the 754 rows that are really new, accuracy is about 94%. You can measure it with `check_new_rows.py`.
- **It is tiny.** 4,609 parameters, trained in about ten seconds on a laptop, with no graphics card needed.

## How it works

Each clue is coded -1, 0 or 1. Three layers of 64, 32 and 16 neurons weigh them, and one last neuron gives the verdict. Dropout switches off part of the neurons during training, so the network cannot rely on a single clue. The data is split 80/20 with the same share of phishing on both sides, and the scaling is learned from the training part only.

## What I would do next

- Remove the repeated rows before splitting the data, so the test only holds new cases.
- Move the decision threshold. At 0.5 both mistakes count the same, but a phishing site that gets through costs more than an honest site that is blocked.

## Run it

```powershell
git clone https://github.com/Saifeddin0Nairi/phishing-website-ann.git
cd phishing-website-ann
pip install -r requirements.txt
jupyter notebook phishing_ann.ipynb
python check_new_rows.py
```

The notebook keeps its original results. Since the course, only the path to the data file changed, and one leftover error message from an earlier run was removed.

## Data and credit

The 30 clues and their coding are those of [Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) by Rami Mohammad and Lee McCluskey, UCI Machine Learning Repository, [doi:10.24432/C51W2X](https://doi.org/10.24432/C51W2X), shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The file in `data/` is the version used in class, with 8,955 rows.

My main project is [SOC Copilot](https://github.com/Saifeddin0Nairi/soc-copilot-nids): two neural networks that filter network traffic and name the attack.
