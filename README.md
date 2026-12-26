# Cat Breed Detector

Upload a cat photo or paste an image link, and the app returns its three most likely breeds out of 20.

Try it: [cat-breed-detector.streamlit.app](https://cat-breed-detector.streamlit.app/)

## Results

Tested on 1,080 photos the model had not seen:

| Measure | Score |
|---|---|
| Correct breed on the first guess | 75.3% |
| Correct breed in the top three | 94.0% |
| Average F-score | 75.2% |

![One sample per breed with the true and predicted label](assets/cat-prediction.png)

Green labels are correct, red labels are wrong. The most common mistake is calling a Maine Coon a Norwegian Forest cat. Turkish Van and Turkish Angora also get mixed up, and mixed breeds such as Domestic Long Hair are hard.

## How it was made

We fine-tuned EfficientNetV2-S in PyTorch with image augmentation. Training and evaluation are in the [Colab notebook](https://colab.research.google.com/drive/1AwfTfBSdPDQI-DJv8l1m9WIJxmTJP5YQ). The model file is stored on Hugging Face and downloaded when the app starts.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Team

Nabiel Alfallah Herdiana, Rasyid Abdurrahman, Yaafi Ferdian Syahputra, and Farhan Alkarimi
