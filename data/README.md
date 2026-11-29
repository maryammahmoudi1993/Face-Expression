# Data

## The real data of the 2022 project: FER2013, **not included and not used here**

The 2022 script was written for **FER2013**: about 36,000 grey pictures of faces (48 x 48 pixels) labelled with one of 7 expressions (angry, disgust, fear, happy, sad, surprise, neutral). It was published as a Kaggle competition data set (Goodfellow et al., 2013) and the faces come from web image searches.

- **I could not download it here**: Kaggle and the usual mirrors are blocked in the environment where this project was written.
- **I could not read its terms** (the Kaggle competition rules page is also blocked). Data sets released for a competition usually restrict their use; the FER+ project of Microsoft, which relabelled FER2013, says on its page that it cannot host the image content and points to Kaggle. I therefore **did not assume that the pictures may be redistributed**, committed no picture, and did not use FER2013 in the notebooks.
- **Personal data and labels:** the faces are of real people, collected from the web; the labels are noisy (the creators report that human accuracy against these labels is only about 65%; Goodfellow et al., 2013, not checked here).
- **If you want to use it yourself:** get it from the original source and accept its terms there. Then `src/fer2013.py` can read the two usual layouts (the Kaggle csv and a folder per expression); both loaders are tested here only on tiny synthetic files of the same layout, **never on the real data**.

## What the notebooks use instead: synthetic cartoon faces

All pictures in this repository are **drawn by code** (`src/expression.py`): 48 x 48 grey cartoon faces with seven expressions, made from an ellipse, two eyes, two eyebrows and a mouth. Position, size, brightness, background, strength of the expression, noise and blur are random, and the expression parameters are jittered so that mild expressions look alike.
Nobody is shown, nobody's rights are concerned, the data can be regenerated from the seed in seconds (nothing is stored), and every face comes with a mask of the pixels that really carry the expression (mouth and eyebrows).

**This is a deliberate trade-off:** the synthetic task is much simpler than real faces, so **no number in this repository says how well a model would do on real facial expressions.** What the synthetic data allow is a controlled test of *method*: an honest split, a fair model comparison, and above all a check of whether an explanation (Grad-CAM) points where the answer really is.
