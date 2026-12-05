<div align="center">

<img src="assets/banner.svg" alt="Auto-label with Ultralytics VLM1, then train YOLO on Google Colab" width="100%">

<br>

[![Ultralytics Platform](https://img.shields.io/badge/Ultralytics-Platform-042AFF?style=for-the-badge)](https://platform.ultralytics.com)
[![Open In Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/eng-Aly/ultralytics-autolabel-training-guide/blob/main/ultralytics_labels_YOLO_Training.ipynb)
[![Task](https://img.shields.io/badge/Task-Object%20Detection-111F68?style=for-the-badge)](#)
[![Cost](https://img.shields.io/badge/Auto--annotation-Free-2ea44f?style=for-the-badge)](#account-creation--credits)

### Automatically label your dataset with a vision-language model, then train a YOLO detector on a free GPU.

</div>

---

## Overview

This guide walks through a complete object-detection workflow:

- **Auto-label** a folder of raw photos with **Ultralytics VLM1**, with no bounding boxes drawn by hand.
- **Fine-tune** your own YOLO model, or start from an official one, using those labels.
- **Train on Google Colab** with a free T4 GPU while metrics stream back to the Ultralytics Platform.

```mermaid
flowchart LR
    A[Raw photos] --> B[Create dataset<br/>on Ultralytics Platform]
    B --> C[Name your classes<br/>e.g. red_box]
    C --> D[Auto-annotate<br/>with VLM1]
    D --> E[New Model:<br/>copy local command]
    E --> F[Colab notebook<br/>T4 GPU]
    F --> G[Results stream back<br/>to your Platform project]

    style D fill:#ddff00,stroke:#111F68,color:#111F68
    style F fill:#F9AB00,stroke:#111F68,color:#111F68
```

---

## Table of Contents

1. [Account creation & credits](#account-creation--credits)
2. [Part A: Prepare and auto-label your data](#part-a-prepare-and-auto-label-your-data)
   - [Step 1: Create a project](#step-1-create-a-project)
   - [Step 2: Add your own model (optional)](#step-2-add-your-own-model-optional)
   - [Step 3: Create a dataset and upload photos](#step-3-create-a-dataset-and-upload-photos)
   - [Step 4: Add classes (naming matters!)](#step-4-add-classes-naming-matters)
   - [Step 5: Run auto-annotation](#step-5-run-auto-annotation)
   - [Step 6: Open the New Model dialog](#step-6-open-the-new-model-dialog)
3. [Part B: Train on Google Colab](#part-b-train-on-google-colab)
4. [Troubleshooting & FAQ](#troubleshooting--faq)
5. [References](#references)

---

## Account creation & credits

Create a free account at **[platform.ultralytics.com](https://platform.ultralytics.com)**. New accounts receive **$5 in free credits**, which can be spent on annotation and cloud training.

<div align="center">
  <img src="assets/01-account-welcome.jpeg" alt="Ultralytics welcome screen showing $5 in free training credits" width="560">
  <br><sub><b>Fig. 1.</b> The welcome screen. Note your username (here <code>ali-ahmed-10</code>); you will need it later.</sub>
</div>

<br>

> [!IMPORTANT]
> **Recommendation: use the credits for auto-annotation only.**
> Ultralytics cloud training is expensive compared to what Colab provides for free. An H200 instance is listed at **$5.29/hr**, so the entire $5 balance is spent in under an hour.
> Label your data on the Platform, then **train locally or on Colab**, which is what this guide covers.

---

## Part A: Prepare and auto-label your data

> [!NOTE]
> The steps below describe **fine-tuning your own model**. If you are starting from an official YOLO model, skip Step 2.

### Step 1: Create a project

A *project* groups your models and training runs. In the sidebar, click the **`+`** next to **Train**, enter a project name, and select **Create Project**.

<div align="center">
  <img src="assets/02-create-project.jpg" alt="New Project dialog with project name Robocon26" width="900">
  <br><sub><b>Fig. 2.</b> The <b>+</b> button (red) opens the dialog; <b>Create Project</b> (green) confirms.</sub>
</div>

<br>

> [!TIP]
> The **URL slug** (here `robocon26`) becomes part of your project path: `username/robocon26`. You will use it in the notebook as `PROJECT`.

### Step 2: Add your own model (optional)

> Only required if you already have a `.pt` model that you want to **fine-tune**.
> If you are starting from an official YOLO model, skip this step and select it in Step 6.

Open your project and drop your `.pt` file (up to 1 GB) into the upload area under **Models**.

<div align="center">
  <img src="assets/03-add-model.png" alt="Project page with the Drop .pt model files area highlighted" width="900">
  <br><sub><b>Fig. 3.</b> Drag your <code>.pt</code> file into the highlighted area. It then appears in the model list (here <code>best_final</code>).</sub>
</div>

### Step 3: Create a dataset and upload photos

In the sidebar under **Annotate**, create a **new dataset**, choose the **Detect** task, and drag and drop your photos. The Platform automatically splits them into **Train / Val / Test** sets.

<!-- When you have the screenshot, drop it in assets/ and uncomment:
<div align="center">
  <img src="assets/04-create-dataset.png" alt="Create new dataset dialog" width="900">
  <br><sub><b>Fig. 4.</b> Creating a new dataset.</sub>
</div>
-->

> [!TIP]
> Varied photos (angles, lighting, backgrounds, distances) produce a more robust model.

### Step 4: Add classes (naming matters!)

Open your dataset and select the **Classes** tab.

<div align="center">
  <img src="assets/04-classes-button.webp" alt="Dataset page with the Classes tab highlighted" width="900">
  <br><sub><b>Fig. 4.</b> The <b>Classes</b> tab, next to <i>Images</i> and <i>Charts</i>.</sub>
</div>

<br>

Enter each class in the **Add new class…** field at the bottom of the table.

<div align="center">
  <img src="assets/05-name-classes.png" alt="Classes table with one class named red_box" width="900">
  <br><sub><b>Fig. 5.</b> A single class, <code>red_box</code>. The index (<code>0</code>) is the class ID that YOLO uses.</sub>
</div>

<br>

> [!WARNING]
> **Name classes in plain, descriptive language that the VLM can understand.**
> VLM1 uses your class names to decide what to look for. Project-specific or internal names carry no meaning for it.
>
> | Poor (no visual meaning) | Better (describes appearance) |
> |---|---|
> | `robocon scroll` | `red_box` |
> | `mustika` | `ball` |
>
> Rule of thumb: if a stranger could find the object in the photo from the name alone, the model can too.

### Step 5: Run auto-annotation

Return to the **Images** tab and select **Auto-annotate images** (top right).

<div align="center">
  <img src="assets/06-auto-annotate-button.webp" alt="Auto-annotate images button highlighted" width="900">
  <br><sub><b>Fig. 6.</b> The <b>Auto-annotate images</b> button. The dataset shows <i>Not Ready</i> until it has labels.</sub>
</div>

<br>

The **Batch Annotation** dialog opens and previews the model's detections on three sample images before you commit.

<div align="center">
  <img src="assets/07-auto-annotate-tab.png" alt="Batch Annotation dialog with Ultralytics VLM1 2B and sample detections" width="900">
  <br><sub><b>Fig. 7.</b> Select <b>Ultralytics VLM1 2B</b>, verify that the sample boxes look correct, then select <b>Start</b>.</sub>
</div>

<br>

| Setting | Description |
|---|---|
| **Model:** *Ultralytics VLM1 2B* | Detects your dataset's classes (1–200) using model-specific thresholds |
| **Include annotated images** | **Off** (default): only unlabeled images are processed. **On**: also adds detections to already-labeled images while **keeping their existing labels** |
| **Estimated cost** | Shown as **Free** at the time of writing ("free for a limited time") |

> [!TIP]
> If the sample boxes are wrong, select **Cancel**, rename the class to something more descriptive (Step 4), and preview again. Improving the class name is usually enough.

### Step 6: Open the New Model dialog

When annotation finishes, your dataset has labels and is ready for training. Select **New Model** (top right, next to *Auto-annotate images*; see Fig. 6) to open the training dialog.

<!-- When you have the screenshot, drop it in assets/ and uncomment:
<div align="center">
  <img src="assets/08-new-model-button.png" alt="New Model button" width="900">
  <br><sub><b>Fig. 8.</b> The <b>New Model</b> button.</sub>
</div>
-->

Under **Base Model**, choose a starting point:

| Option | When to use | Where to find it |
|---|---|---|
| **My Models** | You are **fine-tuning** a model you uploaded in Step 2 (or a previous run) | *My Models* tab, then your project, then the model |
| **Official** | You are new to the workflow, or want to start from an official pretrained model | *Official* tab, then a YOLO model matching your size and speed needs |

#### Base model selection

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/08-train-local-model.webp" alt="Base model picker on the My Models tab" width="100%">
      <br><b>My Models (fine-tuning)</b>
      <br><sub>Open the <b>My Models</b> tab (highlighted) and select your uploaded model, for example <code>best_final</code>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/08-train-official-model.png" alt="Base model picker on the Official tab" width="100%">
      <br><b>Official models</b>
      <br><sub>Open the <b>Official</b> tab and select an official YOLO model as your starting point.</sub>
    </td>
  </tr>
</table>

---

## Part B: Train on Google Colab

With the labels generated, you can now train on a free GPU.

### B1: Choose local training and copy your three values

In the **Train New Model** dialog, choose **local training** (instead of cloud) so the Platform generates a command for you. From it, copy the three values the notebook needs:

| # | Value | Format | Where to find it |
|---|---|---|---|
| 1 | **API key** | `ul_xxxxxxxx…` | Platform, *Settings → API Keys* ([docs](https://docs.ultralytics.com/platform/account/api-keys/)) |
| 2 | **Model URI** | `ul://username/project/model` | The generated command, or your model page |
| 3 | **Dataset URI** | `ul://username/datasets/dataset-name` | The generated command, or your dataset page |

> [!CAUTION]
> **Never paste your API key into a code cell or commit it to GitHub.** The notebook reads it from **Colab Secrets**, so it is never saved in the file.

> [!TIP]
> Copy the URIs from the Platform instead of typing them. A slug can differ from the display name (for example, a model shown as `best_final` may have the slug `bestfinal`).

### B2: Open the notebook in Colab

Click the badge below, or upload [`ultralytics_labels_YOLO_Training.ipynb`](ultralytics_labels_YOLO_Training.ipynb) to [colab.research.google.com](https://colab.research.google.com).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eng-Aly/ultralytics-autolabel-training-guide/blob/main/ultralytics_labels_YOLO_Training.ipynb)

### B3: Configure Colab

1. Select **Runtime → Change runtime type → T4 GPU**.
2. Open the **Secrets** panel (key icon) on the left and select **Add new secret**:
   - Name: `ULTRALYTICS_API_KEY`
   - Value: your `ul_…` key
   - Enable **Notebook access**.

### B4: Add your links and run

In the configuration cell, **replace the two URIs and the project with your own**:

```python
#####YOU MUST PUT YOUR OWN LINKS IN THE MODEL_URI AND DATASET_URI#####

MODEL_URI   = "ul://<username>/<project>/<model>"      # your model link from the Ultralytics tab
DATASET_URI = "ul://<username>/datasets/<dataset>"     # your dataset link from the Ultralytics tab
TASK        = "detect"
PROJECT     = "<username>/<project>"                   # where results are sent back to
```

Then run the cells **from top to bottom**:

| Cell | Purpose |
|---|---|
| **Install** | Installs `ultralytics>=8.4.120` (required to import datasets directly from the Platform) and `nest_asyncio` |
| **Authenticate** | Loads your API key from Colab Secrets and checks that it starts with `ul_` |
| **Configuration** | Sets your model, dataset, task, project, and training arguments |
| **Train** | Loads the model, applies `nest_asyncio`, and starts `model.train(...)` |

### Training settings

```python
TRAIN_ARGS = {
    "epochs": 100,
    "imgsz": 640,
    "batch": -1,
}
```

| Argument | Meaning | Tuning tip |
|---|---|---|
| `epochs` | Number of complete passes over the entire training set | For small datasets, 100 or more is common. If metrics plateau early, you can stop sooner |
| `imgsz` | Length of the longest image side in pixels; the other side is scaled to preserve the aspect ratio | Increase to `800` or `1024` for small objects (slower, more VRAM) |
| `batch` | Images per step. **`-1` selects the batch size automatically** based on available VRAM | Leave at `-1` on Colab |

### B5: Review your results

When training finishes, open your **project on the Ultralytics Platform**. The run, its metrics (precision, recall, mAP, losses), and the resulting model are available there.

> [!WARNING]
> Colab's local files are **temporary** and are lost when the runtime disconnects. The **Platform project is your persistent copy**, so download your trained `.pt` file from there.

---

## Troubleshooting & FAQ

<details>
<summary><b>Colab cannot read <code>ULTRALYTICS_API_KEY</code></b></summary>

Add the key in the **Secrets** panel and make sure **Notebook access** is enabled. The secret name must match exactly.
</details>

<details>
<summary><b><code>The secret does not look like an Ultralytics API key</code></b></summary>

Keys start with `ul_`. Generate a new one under *Settings → API Keys* and paste only the key itself, without quotes or spaces.
</details>

<details>
<summary><b>Dataset import fails or an event-loop error appears</b></summary>

Make sure the install cell ran and that `nest_asyncio.apply()` executes **before** `model.train()`. The dataset import is asynchronous, like the notebook itself, so it requires nested async. Also confirm `ultralytics>=8.4.120`, and restart the runtime after upgrading if Colab prompts you to.
</details>

<details>
<summary><b>The auto-generated labels look wrong</b></summary>

1. Rename the class to describe what the object looks like (Step 4).
2. Re-run the preview in the Batch Annotation dialog.
3. Auto-annotation never changes existing labels, so you can safely fix class names and re-run on unlabeled images.
</details>

<details>
<summary><b>CUDA out of memory</b></summary>

Set `"batch": 8` (or lower) instead of `-1`, or reduce `imgsz` to `512`.
</details>

<details>
<summary><b>Do I need to upload a model in Step 2?</b></summary>

No. It is only required if you want to **fine-tune your own `.pt` file**. Otherwise, select an **Official** model in Step 6.
</details>

---

## References

- [Ultralytics API keys](https://docs.ultralytics.com/platform/account/api-keys/)
- [Platform datasets](https://docs.ultralytics.com/platform/data/datasets/)
- [Remote / cloud training](https://docs.ultralytics.com/platform/train/cloud-training/)

<div align="center">
<sub>Not affiliated with Ultralytics. Screenshots are from the Ultralytics Platform.</sub>
</div>