# PrivFedTalk

One minute of video is enough to teach a talking-face model how one person's mouth looks. It can be done on that person's own machine, with a file of 256 kB.

PrivFedTalk takes a public model (MuseTalk 1.5), leaves it frozen, and trains a very small add-on for one person. It then measures how early or late the lips are and corrects that. We also tested whether people gain anything by sharing their add-ons through a server. In our test they did not.

Note: there are two versions of this paper. The results of version 1 (April 2026) are not valid. This page describes version 2. See [the two versions](#the-two-versions-of-the-paper).

![System](docs/media/system.png)

## See the timing problem

![Mouth opening of the real recording and of the output, before and after the timing correction](docs/media/mouth_timing.gif)

The black line is how far the real mouth is open. The blue line is the mouth that PrivFedTalk made, for a new speaker (020), played at half speed. The lips come two frames off. Moving the video by two frames brings the lines closer (correlation 0.40 to 0.45 on this clip). The blue line also stays lower than the black one, because the add-on makes the mouth move a little less than in real life. These are measured values, and the same clip is shown in the paper. There is also an [mp4 version](docs/media/mouth_timing.mp4).

## Results on people the method had never been tuned on

The method was built on eight speakers. The rules of the main tests were written down first, and then it was tested on 32 other speakers.

| Question | Before | After | People who improved |
|---|---|---|---|
| Is the mouth shape closer to the real one? (landmark error, lower is better) | 0.0549 | 0.0524 | 29 of 32 |
| Is the mouth picture closer? (PSNR, dB) | 21.40 | 22.02 | 32 of 32 |
| Are the lips on time after the correction? (SyncNet margin) | 4.31 | 8.51 | 26 of 28 |

![SyncNet margin of every held-out speaker before and after the timing correction](docs/media/result_timing.png)

![Change of every held-out speaker after personalization](docs/media/result_personalization.png)

The second chart shows all 32 speakers, including the three whose mouth shape got worse (red crosses). The first has 28, because the timing score did not work on the real videos of the other four.

## Sample frames

![Real frames and outputs for four held-out speakers](docs/media/frames_personalization.jpg)

From left to right for each person: real frame, frozen MuseTalk, personalized, personalized with the timing correction. Speakers and frames were chosen by a fixed rule before anyone looked at them, so weak examples are included. Look at the closed lips of the real person in the upper rows of 020 and 026: the last column comes closer.

![The same frames from five generators](docs/media/frames_generators.jpg)

The same moments from five generators. LatentSync 1.5 and VideoReTalking show sharper lips and teeth in several frames.

All columns except "Real" are synthetic. The frames are cropped or generated from the public [HDTF dataset](https://github.com/MRzzm/HDTF) (CC BY 4.0). The people shown did not take part in this project and do not endorse it.

## A video made from one photo

![Talking video made from one photo of the first author](docs/media/photo_demo.gif)

[Watch it with sound (mp4)](docs/media/photo_demo.mp4). This is real output of the script below, made from one photo of Soumya Mazumdar, who agreed to it. The voice is a computer voice. No add-on was used, because one photo is not enough to train one. You can see what is then missing: the model does not know his beard and blurs it.

## Try it with your own photo

You do not need any file from us for this. You need Python, git, ffmpeg and about 5 GB of free disk space. A graphics card (GPU) makes it fast. Without one, a 5 second video took about 33 minutes on a 2-core computer.

1. Get the code and install it.

```bash
git clone https://github.com/mazumdarsoumya/PrivFedTalk.git
cd PrivFedTalk
pip install -r easy/requirements.txt
python easy/privfedtalk_easy.py setup
```

The last command downloads the public MuseTalk code and weights (about 4 GB) and checks that they are the version used in the paper.

2. Choose a photo. Use a clear front view with the mouth closed, good light and nothing in front of the face.

3. Choose a sound file with clear speech and no music.

4. Make the video.

```bash
python easy/privfedtalk_easy.py render --photo me.jpg --audio speech.wav --out talk.mp4 --consent
```

`--consent` means that the person in the photo is you or has agreed. Every video gets the words "AI-generated video" in the corner. If the lips come late, add `--shift 1` or `--shift 2`. If they come early, use `--shift -1` or `--shift -2`.

## Train it on yourself

This is the step that teaches the model one person's mouth.

1. Record about 60 seconds of yourself. Look at the camera, talk normally, keep your face in view and use good light.

2. Train. In the paper this took about 2.3 minutes on a T4 GPU. A CPU is too slow for the full training.

```bash
python easy/privfedtalk_easy.py train --video me.mp4 --out my_addon.pt --consent
```

3. Use your add-on.

```bash
python easy/privfedtalk_easy.py render --photo me.jpg --audio speech.wav --addon my_addon.pt --out talk.mp4 --consent
```

Take the photo from the same day as the video if you can. The add-on helps most when the new video looks like the training video.

Your video, photo and add-on stay on your computer. The easy script uses the training recipe of the paper but a simpler face finder, so its numbers will differ a little from the paper. We tested all three commands on a CPU, the training only with a few steps. The full training with this script has not been run on a GPU yet. The code of the paper's own runs is described in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Put it into your own program

The simplest way is to call the script from your program.

```python
import subprocess
subprocess.run(["python", "easy/privfedtalk_easy.py", "render", "--photo", "me.jpg", "--audio", "speech.wav",
                "--addon", "my_addon.pt", "--out", "talk.mp4", "--consent"], check=True)
```

If you already run MuseTalk 1.5, add the trained numbers to its U-Net once. After that it runs at its normal speed.

```python
import torch
addon = torch.load("my_addon.pt", map_location="cpu", weights_only=True)["state"]
with torch.no_grad():
    for name, x in addon.items():
        w = unet.get_submodule(name).weight          # unet is your loaded MuseTalk 1.5 U-Net
        w += (x["B"] @ x["A"] / 4).to(w)
```

## Ask for our checkpoints

You do not need our checkpoints for your own face. An add-on fits one person: in our test, another person's add-on gave less than half of the gain. The checkpoints of the study belong to the speakers in it and are personal data, so they are not public.

If you need them to check our research, write to reachme@soumyamazumdar.com and say:

1. your name and institute
2. what you want to do with them
3. which study and which seed you need
4. that you will not pass them on, and will not make videos of the speakers for anything other than this check

Please wait for a written yes. We may say no. The public MuseTalk weights come from [its own page](https://huggingface.co/TMElyralab/MuseTalk) and need no permission from us.

## Against other generators

Five measures were fixed in advance: picture, timing, mouth shape, identity and steadiness.

| Compared with | Better | About equal | Worse | Cannot tell |
|---|---|---|---|---|
| VideoReTalking | 4 | 0 | 0 | 1 |
| SadTalker | 3 | 0 | 0 | 2 |
| Wav2Lip | 2 | 0 | 0 | 3 |
| Frozen MuseTalk 1.5 | 2 | 2 | 0 | 1 |
| LatentSync 1.5 | 1 | 0 | 0 | 4 |

PrivFedTalk had one minute of each person's video and the others did not. It is not shown to be better than LatentSync 1.5, which took about ten times as long to make the same video (709 s against 69 s on a T4).

## Datasets

| Dataset | How this project used it | License of the dataset |
|---|---|---|
| [HDTF](https://github.com/MRzzm/HDTF) | every result of version 2 in the paper and on this page | CC BY 4.0 |
| [RAVDESS](https://zenodo.org/records/1188976) | small early checks only, for example whether the timing score works on frozen MuseTalk (2 speakers, together with 2 speakers of CREMA-D, 40 clips). In 39 of the 40 clips the best timing was within two frames of zero. Not part of the paper's results | CC BY-NC-SA 4.0 |
| [LRS3](https://mm.kaist.ac.kr/datasets/lip_reading/) | version 1 only. Those results are not valid | research use, see its own terms |

So the results of version 2 are shown for HDTF only. Whether they hold on RAVDESS or LRS3 has not been tested. No dataset files are included here. Please get each one from its owner and follow its license.

## What it costs

| Item | Value |
|---|---|
| Trained parameters | 64,000 of 849.9 million |
| Add-on file | 256 kB |
| Training for one person | about 2.3 minutes on a T4 |
| GPU memory | about 4 GiB, up to 13.8 GiB in the first run |
| Extra work per frame after merging | none |

## What did not work

- Sharing through a server (FedAvg, FedProx, ISFA) kept less than 10% of the gain that each person gets alone. This was tested with eight clients.
- An add-on is not anonymous. Each of the 96 add-ons could be matched to another one from the same person's recording.
- Three new training losses were tried to bring back the lost mouth movement. None passed the rule set in advance.
- It is not real time in our setup (2.9 frames per second on a T4).
- No viewers have rated the videos, and only four people were tested on a second recording.

## Check the numbers yourself

No GPU is needed for this.

```bash
git clone https://github.com/mazumdarsoumya/PrivFedTalk.git
cd PrivFedTalk
pip install numpy pandas scipy matplotlib
unzip results/results.zip -d released
python scripts/reproduce_tables.py --results released/results --out tables_out
python scripts/make_figures.py --results released/results --out figures
python tests/test_privacy.py
```

Training, rendering, exact versions and the names of the studies are in [docs/REPRODUCE.md](docs/REPRODUCE.md). The check that the trained weights were really loaded is in [integrity/MODEL_INTEGRITY_AUDIT.md](integrity/MODEL_INTEGRITY_AUDIT.md).

## The two versions of the paper

| | Version 1 | Version 2 |
|---|---|---|
| Where | [arXiv:2604.08037v1](https://arxiv.org/abs/2604.08037v1), April 2026 | [arXiv:2604.08037](https://arxiv.org/abs/2604.08037), being submitted, December 2026 |
| Title | PrivFedTalk: Privacy-Aware Federated Diffusion with Identity-Stable Adapters for Personalized Talking-Head Generation | PrivFedTalk: Personalize Talking Heads Locally, Calibrate Timing, and Measure Federated Utility and Adapter Privacy |
| Generator | run by mistake without trained weights | public MuseTalk 1.5 with checked weights |
| Data | LRS3 | HDTF, 8 speakers to build and 32 others to test |
| Privacy noise | set to zero in the saved runs | measured at several levels |
| Main message | not supported by valid results | train on the device, correct the timing, do not share the add-on |
| Can the results be used? | No | Yes |
| Code | tag `v1-superseded-2026-04` | this branch |

Version 1 will stay readable on arXiv. If only version 1 is listed there, use the results in this repository. Do not use the tables, code or checkpoints of version 1.

## Use it responsibly

A personal talking-face model can be used to imitate someone. Train it only with the consent of the person shown, treat the add-on as personal data, delete it when asked, and label the video as synthetic. Recordings, generated videos of the study speakers and add-ons are not published here. The only talking video on this page shows an author.

## Citation

```bibtex
@misc{mazumdar2026privfedtalk,
  author = {Mazumdar, Soumya and Rakesh, Vineet Kumar and Samanta, Tapas},
  title  = {{PrivFedTalk}: Personalize Talking Heads Locally, Calibrate Timing, and Measure Federated Utility and Adapter Privacy},
  note   = {Manuscript},
  year   = {2026}
}
```

Code: MIT license. Third-party models and datasets keep their own licenses. Contact: reachme@soumyamazumdar.com
