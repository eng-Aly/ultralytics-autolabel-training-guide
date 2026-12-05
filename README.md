<div align="center">

<img src="assets/banner.svg" alt="Auto-label with Ultralytics VLM1, then train YOLO on Google Colab" width="100%">

<br>

[![Ultralytics Platform](https://img.shields.io/badge/Ultralytics-Platform-042AFF?style=for-the-badge)](https://platform.ultralytics.com)
[![Open In Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/eng-Aly/ultralytics-autolabel-training-guide/blob/main/ultralytics_labels_YOLO_Training.ipynb)
[![Task](https://img.shields.io/badge/Task-Object%20Detection-111F68?style=for-the-badge)](#)
[![Cost](https://img.shields.io/badge/Auto--annotation-Free-2ea44f?style=for-the-badge)](#-account-creation--credits)

### Stop labeling by hand. Let a vision-language model do it, then train on a free GPU.

</div>

---

## 📖 What you'll learn

By the end of this guide you will be able to:

- 🏷️ **Auto-label** a folder of raw photos with **Ultralytics VLM1**, no bounding boxes drawn by hand
- 🧠 **Fine-tune** your own YOLO model (or start from an official one) on those labels
- ☁️ **Train on Google Colab** with a free T4 GPU, while metrics stream back live to the Ultralytics Platform

```mermaid
flowchart LR
    A[📸 Raw photos] --> B[🗂️ Create dataset<br/>on Ultralytics Platform]
    B --> C[✏️ Name your classes<br/>e.g. red_box]
    C --> D[🪄 Auto-annotate<br/>with VLM1]
    D --> E[🧪 New Model →<br/>copy local command]
    E --> F[🐍 Colab notebook<br/>T4 GPU]
    F --> G[📈 Results stream back<br/>to your Platform project]

    style D fill:#ddff00,stroke:#111F68,color:#111F68
    style F fill:#F9AB00,stroke:#111F68,color:#111F68
```

---

## 🧭 Table of contents

1. [Account creation & credits](#-account-creation--credits)
2. [Part A: Prepare and auto-label your data](#-part-a--prepare-and-auto-label-your-data)
   - [Step 1: Create a project](#step-1--create-a-project)
   - [Step 2: Add your own model (optional)](#step-2--add-your-own-model-optional)
   - [Step 3: Create a dataset and upload photos](#step-3--create-a-dataset-and-upload-photos)
   - [Step 4: Add classes (naming matters!)](#step-4--add-classes-naming-matters)
   - [Step 5: Press Auto-annotate](#step-5--press-auto-annotate)
   - [Step 6: Open the New Model tab](#step-6--open-the-new-model-tab)
3. [Part B: Train on Google Colab](#-part-b--train-on-google-colab)
4. [Troubleshooting & FAQ](#-troubleshooting--faq)
5. [Repo structure](#-repo-structure)

---

## 🔐 Account creation & credits

Create a free account at **[platform.ultralytics.com](https://platform.ultralytics.com)**. New accounts receive **$5 in free credits** that can be spent on annotation and cloud training.

<div align="center">
  <img src="assets/01-account-welcome.jpeg" alt="Ultralytics welcome screen showing $5 in free training credits" width="560">
  <br><sub><b>Fig. 1</b>: the welcome screen. Note your username (here <code>ali-ahmed-10</code>); you'll need it later.</sub>
</div>

<br>

> [!IMPORTANT]
> **My recommendation: use the credits for auto-annotation only.**
> Ultralytics cloud training is unreasonably expensive compared to what Colab gives you for free (an H200 instance is listed at **$5.29/hr**, so the whole $5 balance is gone in under an hour).
> Do the labeling on the Platform, then **train locally or on Colab**, which is exactly what this repo teaches.

---

## 🪄 Part A: Prepare and auto-label your data

> [!NOTE]
> The steps below are for **fine-tuning your own model**. If you're starting from scratch with an official YOLO model, just skip Step 2.

### Step 1: Create a project

A *project* is the folder that holds your models and training runs. In the sidebar, click the **`+`** next to **Train**, give the project a name, and press **Create Project**.

<div align="center">
  <img src="assets/02-create-project.jpg" alt="New Project dialog with project name Robocon26" width="900">
  <br><sub><b>Fig. 2</b>: the <b>+</b> button (red) opens the dialog; <b>Create Project</b> (green) confirms.</sub>
</div>

<br>

> [!TIP]
> The **URL slug** (here `robocon26`) becomes part of your project path: `username/robocon26`. You'll paste it into the notebook as `PROJECT`.

### Step 2: Add your own model (optional)

> Only needed if you already have a `.pt` model you want to **fine-tune**.
> **Starting from zero?** Skip this step and pick an official YOLO model in Step 6.

Open your project and drop your `.pt` file (up to 1 GB) into the upload box under **Models**.

<div align="center">
  <img src="assets/03-add-model.png" alt="Project page with the Drop .pt model files area highlighted" width="900">
  <br><sub><b>Fig. 3</b>: drag your <code>.pt</code> file into the highlighted area. It will then appear in the model list (here <code>best_final</code>).</sub>
</div>

### Step 3: Create a dataset and upload photos

In the sidebar under **Annotate**, create a **new dataset**, choose the **Detect** task, and drag & drop all your photos in. The Platform automatically splits them into **Train / Val / Test**.

<!-- When you have the screenshot, drop it in assets/ and uncomment:
<div align="center">
  <img src="assets/04-create-dataset.png" alt="Create new dataset dialog" width="900">
  <br><sub><b>Fig. 4</b>: creating a new dataset.</sub>
</div>
-->

> [!TIP]
> More varied photos (angles, lighting, backgrounds, distances) = a better model. Auto-labeling is cheap, so don't be shy.

### Step 4: Add classes (naming matters!)

Open your dataset and click the **Classes** tab.

<div align="center">
  <img src="assets/04-classes-button.webp" alt="Dataset page with the Classes tab highlighted" width="900">
  <br><sub><b>Fig. 4</b>: the <b>Classes</b> tab, right next to <i>Images</i> and <i>Charts</i>.</sub>
</div>

<br>

Type each class into the **Add new class…** box at the bottom of the table.

<div align="center">
  <img src="assets/05-name-classes.png" alt="Classes table with one class named red_box" width="900">
  <br><sub><b>Fig. 5</b>: one class, <code>red_box</code>. The index (<code>0</code>) is the class ID YOLO will use.</sub>
</div>

<br>

> [!WARNING]
> **Name classes in plain, descriptive language the VLM can understand.**
> VLM1 reads your class names to decide what to look for. Competition jargon or inside names mean nothing to it.
>
> | ❌ Bad (VLM has no idea) | ✅ Good (describes what it *looks like*) |
> |---|---|
> | `robocon scroll` | `red_box` |
> | `mustika` | `ball` |
>
> Rule of thumb: *if a stranger could find it in the photo from the name alone, so can the model.*

### Step 5: Press Auto-annotate

Back on the **Images** tab, click **Auto-annotate images** (top right).

<div align="center">
  <img src="assets/06-auto-annotate-button.webp" alt="Auto-annotate images button highlighted" width="900">
  <br><sub><b>Fig. 6</b>: the <b>Auto-annotate images</b> button. Notice the dataset says <i>Not Ready</i> until it has labels.</sub>
</div>

<br>

The **Batch Annotation** window opens. It previews what the model finds on 3 sample images before you commit.

<div align="center">
  <img src="assets/07-auto-annotate-tab.png" alt="Batch Annotation dialog with Ultralytics VLM1 2B and sample detections" width="900">
  <br><sub><b>Fig. 7</b>: pick <b>Ultralytics VLM1 2B</b>, check the sample boxes look right, then press <b>Start</b>.</sub>
</div>

<br>

| Setting | What it does |
|---|---|
| **Model**: *Ultralytics VLM1 2B* | Detects your dataset's classes (1–200) using model-specific thresholds |
| **Include annotated images** | **Off** (default): only unlabeled images are processed. **On**: also adds what the model finds to already-labeled images, **keeping their existing labels** |
| **Estimated cost** | Shown as **Free** at the time of writing (*"free for a limited time"*) |

> [!TIP]
> Sample boxes wrong? **Cancel**, rename the class to something more descriptive (Step 4), and preview again. Fixing the class name is usually all it takes.

### Step 6: Open the New Model tab

When annotation finishes, your dataset has labels and is ready to train on. Click the **New Model** button (top right, next to *Auto-annotate images*, see Fig. 6) to open the training dialog.

<!-- When you have the screenshot, drop it in assets/ and uncomment:
<div align="center">
  <img src="assets/08-new-model-button.png" alt="New Model button" width="900">
  <br><sub><b>Fig. 8</b>: the <b>New Model</b> button.</sub>
</div>
-->

In **Base Model**, choose where to start from:

| Option | When to use | Where it is |
|---|---|---|
| 🟣 **My Models** | You **fine-tune** a model you uploaded in Step 2 (or a previous run) | *My Models* tab → your project → pick the model |
| 🔵 **Official** | You're **new**, or starting from zero | *Official* tab → pick a YOLO model of your size/speed needs |

#### 🖼️ Base model gallery

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/08-train-local-model.webp" alt="Base model picker on the My Models tab" width="100%">
      <br><b>🟣 Local / fine-tune</b>
      <br><sub>Open the <b>My Models</b> tab (highlighted) and pick your uploaded model, e.g. <code>best_final</code>.</sub>
    </td>
    <td align="center" width="50%">
      <!-- When you have the screenshot, drop it in assets/ and replace this cell's text with:
      <img src="assets/08-train-official-model.png" alt="Base model picker on the Official tab" width="100%">
      -->
      <br><br>
      <b>🔵 Official model</b>
      <br><sub>Open the <b>Official</b> tab and pick one of the official YOLO models to train from zero.</sub>
    </td>
  </tr>
</table>

---

## 🐍 Part B: Train on Google Colab

Now take the labels you just generated and train for free.

### B1: Choose local training and copy your three values

In the **Train New Model** dialog, pick **local training** (instead of cloud) so the Platform generates a command for you. From it, copy the three things the notebook needs:

| # | Value | Looks like | Where to find it |
|---|---|---|---|
| 1 | 🔑 **API key** | `ul_xxxxxxxx…` | Platform → *Settings → API Keys* ([docs](https://docs.ultralytics.com/platform/account/api-keys/)) |
| 2 | 🧠 **Model URI** | `ul://username/project/model` | The generated command / your model page |
| 3 | 🗂️ **Dataset URI** | `ul://username/datasets/dataset-name` | The generated command / your dataset page |

> [!CAUTION]
> **Never paste your API key into a code cell or commit it to GitHub.** The notebook reads it from **Colab Secrets** so it never gets saved in the file.

> [!TIP]
> Always **copy the URIs from the Platform** instead of typing them. The slug can differ from the display name (for example, a model shown as `best_final` may have the slug `bestfinal`).

### B2: Open the notebook in Colab

Click the badge below, or upload [`ultralytics_labels_YOLO_Training.ipynb`](ultralytics_labels_YOLO_Training.ipynb) to [colab.research.google.com](https://colab.research.google.com).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eng-Aly/ultralytics-autolabel-training-guide/blob/main/ultralytics_labels_YOLO_Training.ipynb)

### B3: Set up Colab

1. **Runtime → Change runtime type → T4 GPU**
2. Click the 🔑 **Secrets** panel on the left, then **Add new secret**:
   - Name: `ULTRALYTICS_API_KEY`
   - Value: your `ul_…` key
   - Toggle **Notebook access** → **on**

### B4: Paste your links and run

Open the configuration cell and **replace the two URIs and the project with your own**:

```python
#####YOU MUST PUT YOUR OWN LINKS IN THE MODEL_URI AND DATASET_URI#####

MODEL_URI   = "ul://<username>/<project>/<model>"      # your model link from the Ultralytics tab
DATASET_URI = "ul://<username>/datasets/<dataset>"     # your dataset link from the Ultralytics tab
TASK        = "detect"
PROJECT     = "<username>/<project>"                   # where results are sent back to
```

Then run the cells **top to bottom**:

| Cell | What it does |
|---|---|
| **1. Install** | Installs `ultralytics>=8.4.120` (needed to import datasets straight from the Platform) and `nest_asyncio` |
| **3. Authenticate** | Loads your API key from Colab Secrets and checks it starts with `ul_` |
| **4. Config** | Your model, dataset, task, project and training arguments |
| **5. Train** | Loads the model, applies `nest_asyncio`, and starts `model.train(...)` |

### 🎛️ Training settings explained

```python
TRAIN_ARGS = {
    "epochs": 100,
    "imgsz": 640,
    "batch": -1,
}
```

| Argument | Meaning | Tuning tip |
|---|---|---|
| `epochs` | How many complete passes the model makes over the entire training set | Small dataset? Try 100+. Metrics flat for a long time? Stop earlier |
| `imgsz` | Longest side of the image in pixels; the other side is resized to keep the aspect ratio | Raise to `800`/`1024` for small objects (slower, more VRAM) |
| `batch` | Images per step. **`-1` = auto**, Ultralytics picks the largest size that fits your VRAM | Leave at `-1` on Colab |

### B5: See your results

When training finishes, open your **project on the Ultralytics Platform**. The run, its metrics (precision, recall, mAP, losses) and the resulting model are all there.

> [!WARNING]
> Colab's local files are **temporary**. They disappear when the runtime disconnects. The **Platform project is your permanent copy**, so download your trained `.pt` from there.

<div align="center">

🎉 **That's it!** Photos in → labels out → trained detector.

</div>

---

## 🩺 Troubleshooting & FAQ

<details>
<summary><b>❓ Colab says it can't read <code>ULTRALYTICS_API_KEY</code></b></summary>

Add it in the 🔑 **Secrets** panel and make sure **Notebook access** is toggled on. The name must match exactly.
</details>

<details>
<summary><b>❓ <code>The secret does not look like an Ultralytics API key</code></b></summary>

Keys start with `ul_`. Generate a fresh one in *Settings → API Keys* and paste only the key itself, with no quotes or spaces.
</details>

<details>
<summary><b>❓ Dataset import fails / event loop error</b></summary>

Make sure the install cell ran and that `nest_asyncio.apply()` runs **before** `model.train()`. The dataset import is asynchronous, just like the notebook itself, so it needs nested async. Also confirm `ultralytics>=8.4.120` (restart the runtime after upgrading if Colab asks you to).
</details>

<details>
<summary><b>❓ The auto-labels look wrong</b></summary>

1. Rename the class to describe what it *looks like* (Step 4).
2. Re-run the preview in the Batch Annotation window.
3. Existing labels are never changed by auto-annotation, so you can safely fix and re-run on unlabeled images.
</details>

<details>
<summary><b>❓ CUDA out of memory</b></summary>

Set `"batch": 8` (or lower) instead of `-1`, or reduce `imgsz` to `512`.
</details>

<details>
<summary><b>❓ Do I need to upload a model in Step 2?</b></summary>

No. Only if you want to **fine-tune your own `.pt`**. Otherwise pick an **Official** model in Step 6.
</details>

---

## 🗂️ Repo structure

```text
.
├── README.md                              # you are here
├── ultralytics_labels_YOLO_Training.ipynb # the Colab training notebook
└── assets/
    ├── banner.svg
    ├── 01-account-welcome.jpeg
    ├── 02-create-project.jpg
    ├── 03-add-model.png
    ├── 04-classes-button.webp
    ├── 05-name-classes.png
    ├── 06-auto-annotate-button.webp
    ├── 07-auto-annotate-tab.png
    └── 08-train-local-model.webp
```

---

## 🔗 References

- [Ultralytics API keys](https://docs.ultralytics.com/platform/account/api-keys/)
- [Platform datasets](https://docs.ultralytics.com/platform/data/datasets/)
- [Remote / cloud training](https://docs.ultralytics.com/platform/train/cloud-training/)

<div align="center">
<sub>Made with 💙 · Not affiliated with Ultralytics. Screenshots are from the Ultralytics Platform.</sub>
</div>
