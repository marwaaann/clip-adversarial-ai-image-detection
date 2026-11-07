// Viva presentation for the CLIP adversarial-robustness major project.
// Every number comes from results/ALL_RESULTS.md and the CSVs in results/.
const pptxgen = require("pptxgenjs");
const path = require("path");

// The repository root, worked out from this file's own location, so the deck builds
// wherever the repository is checked out.
const REPO = path.join(__dirname, "..");
const FIG = (f) => path.join(REPO, "results", "figures", f);
const ASSET = (f) => path.join(REPO, "presentation", "assets", f);
const OUT = path.join(REPO, "presentation", "major_project_slides.pptx");

// palette lifted from the Streamlit app
const NAVY = "0F172A";
const BLUE = "2563EB";
const GREEN = "16A34A";
const RED = "DC2626";
const AMBER = "D97706";
const MUTED = "64748B";
const BORDER = "E2E8F0";
const SURFACE = "F8FAFC";
const WHITE = "FFFFFF";

const THEME = {
  name: "CLIPAdversarial",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: NAVY, lt1: WHITE, dk2: "1E293B", lt2: SURFACE,
    accent1: BLUE, accent2: GREEN, accent3: RED, accent4: AMBER,
    accent5: MUTED, accent6: BORDER, hlink: BLUE, folHlink: MUTED,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";           // 13.333 x 7.5 in, 16:9
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Marwan Shafi; Anamika Ajith Kumar";
pres.title = "Detection of Adversarial Attacks in AI-Generated Images Using a CLIP-Based Model";

const W = 13.333, H = 7.5, M = 0.7;          // slide size and margin

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.5, w: W - 2 * M,
        h: 1.6, fontSize: 40, bold: true, color: WHITE, align: "left", valign: "bottom" } } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.2, w: W - 2 * M,
        h: 2.0, fontSize: 16, color: "CBD5E1", align: "left", valign: "top" } } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.45, w: W - 2 * M,
        h: 0.85, fontSize: 32, bold: true, color: NAVY, align: "left", valign: "middle" } } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 1.45, w: W - 2 * M,
        h: 5.3, fontSize: 16, color: NAVY, align: "left", valign: "top" } } },
  ],
  slideNumber: { x: W - 1.1, y: H - 0.5, w: 0.6, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
});

// ---------------------------------------------------------------- helpers
let cardSeq = 0;

/** A white card with a hairline border and a soft shadow. */
function card(s, x, y, w, h, fill) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.08,
    fill: { color: fill || WHITE },
    line: { color: BORDER, width: 1 },
    shadow: { type: "outer", color: "94A3B8", blur: 6, offset: 1, angle: 90, opacity: 0.18 },
    objectName: `card${++cardSeq}`,
  });
}

/** Big number + label, the "stat tile" motif used throughout. */
function stat(s, x, y, w, value, label, color) {
  card(s, x, y, w, 1.5);
  s.addText(value, { x: x + 0.15, y: y + 0.18, w: w - 0.3, h: 0.72, isTextBox: true,
    fontSize: 34, bold: true, color: color || NAVY, align: "center", margin: 0 });
  s.addText(label, { x: x + 0.12, y: y + 0.92, w: w - 0.24, h: 0.48, isTextBox: true,
    fontSize: 12, color: MUTED, align: "center", margin: 0 });
}

/** Numbered step chip used on the method slide. */
function chip(s, x, y, n, text) {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: 0.42, h: 0.42,
    fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
  s.addText(String(n), { x, y, w: 0.42, h: 0.42, isTextBox: true, fontSize: 14,
    bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
  s.addText(text, { x: x + 0.56, y: y - 0.02, w: 3.1, h: 0.5, isTextBox: true,
    fontSize: 14, color: NAVY, valign: "middle", margin: 0 });
}

function bullets(s, items, x, y, w, h, size) {
  s.addText(
    items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i !== items.length - 1 } })),
    { x, y, w, h, isTextBox: true, fontSize: size || 16, color: NAVY,
      paraSpaceAfter: 10, margin: 0 }
  );
}

// ================================================================ 1. Title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
s.addText("Detection of Adversarial Attacks\nin AI-Generated Images", { placeholder: "title" });
s.addText("Using a CLIP-Based Model  \u00b7  a reference-free, single-image attack detector",
  { x: M, y: 4.15, w: W - 2 * M, h: 0.45, isTextBox: true, fontSize: 18, color: "93C5FD", margin: 0 });
s.addText([
  { text: "Marwan Shafi", options: { bold: true, breakLine: true } },
  { text: "Anamika Ajith Kumar", options: { bold: true, breakLine: true } },
  { text: "Supervisor: Dr. Bhoopesh Singh Bhati", options: { breakLine: true } },
  { text: "Dept. of Computer Science and Engineering", options: { breakLine: true } },
  { text: "Indian Institute of Information Technology Sonepat", options: {} },
], { x: M, y: 4.95, w: 7.5, h: 1.9, isTextBox: true, fontSize: 15, color: "CBD5E1",
     lineSpacing: 22, margin: 0 });
s.addNotes(
  "Good morning. Detectors of AI-generated images can be fooled by tiny, invisible changes. " +
  "Our project asks whether a CLIP-based detector can withstand that, and if not, whether the attack can at least be recognised.\n" +
  "The short answer: it cannot be withstood, but it can be recognised from the suspect image alone, within limits we measured.\n" +
  "I am Marwan, this is Anamika, and we were supervised by Dr. Bhati."
);

// ================================================================ 2. Problem
pres.addSection({ title: "Motivation" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Motivation" });
s.addText("The problem we set out to solve", { placeholder: "title" });

card(s, M, 1.5, 5.8, 2.1);
s.addText("1.  AI images are easy to make, hard to spot",
  { x: M + 0.3, y: 1.72, w: 5.2, h: 0.4, isTextBox: true, fontSize: 17, bold: true, color: NAVY, margin: 0 });
s.addText("Diffusion models produce photorealistic images at scale. Detectors are needed because people cannot reliably tell the difference by eye.",
  { x: M + 0.3, y: 2.2, w: 5.2, h: 1.2, isTextBox: true, fontSize: 14, color: MUTED, margin: 0 });

card(s, M + 6.15, 1.5, 5.8, 2.1);
s.addText("2.  The detector is itself a target",
  { x: M + 6.45, y: 1.72, w: 5.2, h: 0.4, isTextBox: true, fontSize: 17, bold: true, color: NAVY, margin: 0 });
s.addText("Whoever uploads a fake image has a direct motive to evade detection. A detector that is accurate but fragile protects nobody.",
  { x: M + 6.45, y: 2.2, w: 5.2, h: 1.2, isTextBox: true, fontSize: 14, color: MUTED, margin: 0 });

card(s, M, 3.95, W - 2 * M, 2.45, SURFACE);
s.addText("What an attack looks like", { x: M + 0.35, y: 4.2, w: 5.6, h: 0.4, isTextBox: true,
  fontSize: 16, bold: true, color: BLUE, margin: 0 });
s.addText("A change of at most 8 grey levels out of 255 — invisible to the eye — is enough to flip the verdict. Our goal: recognise that change from the suspect image alone.",
  { x: M + 0.35, y: 4.62, w: 6.1, h: 1.3, isTextBox: true, fontSize: 15, color: NAVY, margin: 0 });
// two chips instead of a figure: the figure itself appears on the attacks slide
[["8 / 255", "largest pixel change", NAVY],
 ["FAKE → REAL", "the verdict flips", RED]].forEach(([v, l, c], i) => {
  const x = M + 6.95 + i * 2.6;
  s.addShape(pres.ShapeType.roundRect, { x, y: 4.3, w: 2.4, h: 1.7, rectRadius: 0.08,
    fill: { color: WHITE }, line: { color: BORDER, width: 1 } });
  s.addText(v, { x: x + 0.1, y: 4.55, w: 2.2, h: 0.6, isTextBox: true, fontSize: 22,
    bold: true, color: c, align: "center", margin: 0 });
  s.addText(l, { x: x + 0.1, y: 5.3, w: 2.2, h: 0.5, isTextBox: true, fontSize: 12,
    color: MUTED, align: "center", margin: 0 });
});
s.addNotes(
  "There are two problems stacked on each other.\n" +
  "First, AI-generated images are cheap to produce and hard to recognise, so we need automatic detectors.\n" +
  "Second, a detector is just a classifier, and classifiers can be fooled on purpose.\n" +
  "The image on the right is the whole problem in one picture: eight grey levels of change, invisible, and the verdict flips."
);

// ================================================================ 3. Minor project
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Motivation" });
s.addText("Where we started, and what was wrong with it", { placeholder: "title" });

card(s, M, 1.5, 5.6, 1.5, SURFACE);
s.addText("Our minor project", { x: M + 0.3, y: 1.68, w: 5.0, h: 0.35, isTextBox: true,
  fontSize: 15, bold: true, color: MUTED, margin: 0 });
s.addText("A CNN trained from scratch on CIFAKE reached 94.53% accuracy, and FGSM broke it.",
  { x: M + 0.3, y: 2.08, w: 5.0, h: 0.8, isTextBox: true, fontSize: 15, color: NAVY, margin: 0 });

card(s, M, 3.3, 11.93, 1.45);
s.addShape(pres.ShapeType.ellipse, { x: M + 0.3, y: 3.62, w: 0.42, h: 0.42, fill: { color: RED } });
s.addText("1", { x: M + 0.3, y: 3.62, w: 0.42, h: 0.42, isTextBox: true, fontSize: 14,
  bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
s.addText("It needed the clean original image", { x: M + 0.86, y: 3.52, w: 10.5, h: 0.38,
  isTextBox: true, fontSize: 16, bold: true, color: NAVY, margin: 0 });
s.addText("In deployment the clean original is exactly what you do not have. If you had it, you would not need a detector.",
  { x: M + 0.86, y: 3.9, w: 10.5, h: 0.5, isTextBox: true, fontSize: 14, color: MUTED, margin: 0 });

card(s, M, 4.95, 11.93, 1.45);
s.addShape(pres.ShapeType.ellipse, { x: M + 0.3, y: 5.27, w: 0.42, h: 0.42, fill: { color: RED } });
s.addText("2", { x: M + 0.3, y: 5.27, w: 0.42, h: 0.42, isTextBox: true, fontSize: 14,
  bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
s.addText("It reported 100% detection and no false-positive rate", { x: M + 0.86, y: 5.17,
  w: 10.5, h: 0.38, isTextBox: true, fontSize: 16, bold: true, color: NAVY, margin: 0 });
s.addText("Flag every image and you also score 100%. Without a false-alarm rate the number cannot be checked.",
  { x: M + 0.86, y: 5.55, w: 10.5, h: 0.5, isTextBox: true, fontSize: 14, color: MUTED, margin: 0 });

stat(s, M + 6.0, 1.5, 2.6, "94.53%", "CNN on CIFAKE", NAVY);
stat(s, M + 8.9, 1.5, 3.03, "FGSM", "broke it", RED);
s.addNotes(
  "This project builds directly on our minor project, where a small CNN reached 94.53 percent on CIFAKE.\n" +
  "That project had two flaws we wanted to fix.\n" +
  "First, its attack detector compared the image against the clean original, which you never have in practice.\n" +
  "Second, it reported a 100 percent detection rate but never measured false alarms, so the number was not falsifiable.\n" +
  "This project removes both. Our detector sees one image and never the original, and every detection rate we quote comes with a false-alarm rate, measured on 19,000 clean test images and on processed images too."
);

// ================================================================ 4. Research questions
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Motivation" });
s.addText("Three research questions", { placeholder: "title" });
const rq = [
  ["RQ1", "Does a more accurate CLIP-based classifier also resist attack better than a CNN trained from scratch?", BLUE],
  ["RQ2", "Can an attacked image be recognised from that image alone, for attacks never seen in training, and when does this hold?", BLUE],
  ["RQ3", "How do the detector and a JPEG defence hold up against an attacker who knows they are there?", BLUE],
];
rq.forEach(([tag, text, col], i) => {
  const y = 1.75 + i * 1.6;
  card(s, M, y, W - 2 * M, 1.35);
  s.addShape(pres.ShapeType.roundRect, { x: M + 0.32, y: y + 0.38, w: 0.95, h: 0.56,
    rectRadius: 0.08, fill: { color: "DBEAFE" }, line: { color: "DBEAFE", width: 0 } });
  s.addText(tag, { x: M + 0.32, y: y + 0.38, w: 0.95, h: 0.56, isTextBox: true, fontSize: 15,
    bold: true, color: col, align: "center", valign: "middle", margin: 0 });
  s.addText(text, { x: M + 1.45, y: y + 0.26, w: 10.0, h: 0.85, isTextBox: true,
    fontSize: 16, color: NAVY, valign: "middle", margin: 0 });
});
s.addNotes(
  "These give us three research questions.\n" +
  "RQ1: if we make the CLIP classifier more accurate, does it also become harder to attack?\n" +
  "RQ2 is the main one: can we recognise an attacked image from that image alone, including attacks we never trained on, and where does that stop working?\n" +
  "RQ3: what happens when the attacker knows about our detector, or about a JPEG defence?"
);

// ================================================================ 5. Datasets
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Datasets", { placeholder: "title" });

card(s, M, 1.55, 5.8, 2.5);
s.addText("CIFAKE  ·  training and in-distribution test", { x: M + 0.3, y: 1.75, w: 5.2, h: 0.35,
  isTextBox: true, fontSize: 15, bold: true, color: BLUE, margin: 0 });
bullets(s, [
  "100,000 training images (50,000 real / 50,000 fake)",
  "20,000 test images (10,000 / 10,000)",
  "32x32 pixels; fakes from Stable Diffusion 1.4",
  "10,000 training images held back for validation",
], M + 0.3, 2.15, 5.2, 1.75, 14);

card(s, M + 6.15, 1.55, 5.8, 2.5);
s.addText("GenImage  ·  unseen generators", { x: M + 6.45, y: 1.75, w: 5.2, h: 0.35,
  isTextBox: true, fontSize: 15, bold: true, color: BLUE, margin: 0 });
bullets(s, [
  "7,000 images: 3,500 fake + 3,500 real",
  "500 each from 7 generators the models never saw",
  "Large photos shrunk to 32x32",
  "Also tests whether the detector mistakes shrinking for an attack",
], M + 6.45, 2.15, 5.2, 1.75, 14);

card(s, M, 4.35, W - 2 * M, 1.95, SURFACE);
s.addText("The attack subset", { x: M + 0.35, y: 4.55, w: 6.0, h: 0.35, isTextBox: true,
  fontSize: 15, bold: true, color: NAVY, margin: 0 });
s.addText("Gradient attacks through CLIP are expensive on a 4 GB GPU, so attacks use a fixed, stratified subset of 2,000 test images, 1,000 per class, drawn once with seed 42. The attack detector trains on one half and is tested on the other. Clean accuracy still uses all 20,000.",
  { x: M + 0.35, y: 4.95, w: 11.2, h: 1.2, isTextBox: true, fontSize: 14, color: MUTED, margin: 0 });
s.addNotes(
  "We train and test on the full CIFAKE dataset: 100,000 training and 20,000 test images at 32 by 32. Every setting is chosen on a validation split, never on the test set.\n" +
  "GenImage gives us 7,000 images from seven generators the models never saw. Because these are large photos shrunk to 32 by 32, they also test whether our detector confuses shrinking with an attack, which turns out to matter.\n" +
  "Attacks run on a fixed 2,000-image subset; the detector trains on one half and is tested on the other."
);

// ================================================================ 6. Method
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("The final classifier, compared with the CNN", { placeholder: "title" });

card(s, M, 1.55, 5.8, 2.6, SURFACE);
s.addText("Baseline  ·  CNN from the minor project", { x: M + 0.3, y: 1.75, w: 5.2, h: 0.35,
  isTextBox: true, fontSize: 15, bold: true, color: MUTED, margin: 0 });
bullets(s, [
  "Three convolutional blocks, then two dense layers",
  "Trained from scratch on CIFAKE, kept unchanged",
  "94.53% on the 20,000 test images",
], M + 0.3, 2.2, 5.2, 1.7, 14);

card(s, M + 6.15, 1.55, 5.8, 2.6);
s.addText("Ours  ·  frozen CLIP + MLP head", { x: M + 6.45, y: 1.75, w: 5.2, h: 0.35,
  isTextBox: true, fontSize: 15, bold: true, color: BLUE, margin: 0 });
bullets(s, [
  "CLIP ViT-B/32, completely frozen",
  "One hidden layer of 512 units on its embedding",
  "Chosen on validation data from six alternatives",
  "Replaced a linear probe (94.95%) from Stage 1",
], M + 6.45, 2.2, 5.2, 1.7, 14);

s.addText("Pipeline", { x: M, y: 4.4, w: 3.0, h: 0.35, isTextBox: true, fontSize: 15,
  bold: true, color: NAVY, margin: 0 });
["Image 32x32", "Resize to 224", "Frozen CLIP", "MLP head", "REAL / FAKE"].forEach((t, i) => {
  const x = M + i * 2.45;
  s.addShape(pres.ShapeType.roundRect, { x, y: 4.85, w: 2.1, h: 0.75, rectRadius: 0.08,
    fill: { color: i >= 1 && i <= 2 ? "DBEAFE" : WHITE }, line: { color: BORDER, width: 1 } });
  s.addText(t, { x, y: 4.85, w: 2.1, h: 0.75, isTextBox: true, fontSize: 13,
    color: NAVY, align: "center", valign: "middle", margin: 0 });
  if (i < 4) s.addText("→", { x: x + 2.12, y: 4.85, w: 0.3, h: 0.75, isTextBox: true,
    fontSize: 16, bold: true, color: MUTED, align: "center", valign: "middle", margin: 0 });
});
s.addText("Both models take pixels in [0,1] and normalise inside themselves, so the same attack budget applies to both. The encoder uses QuickGELU, the activation its weights were trained with; every result was regenerated after fixing this.",
  { x: M, y: 5.8, w: 11.9, h: 0.7, isTextBox: true, fontSize: 13, color: MUTED, margin: 0 });
s.addNotes(
  "We compare against the CNN from our minor project, kept exactly as it was.\n" +
  "Our classifier freezes CLIP entirely and trains only a small MLP head on its embedding. It replaced the linear probe we started with, after we compared six alternatives on validation data.\n" +
  "One honest note: an early version loaded CLIP with the wrong activation function. We fixed it and regenerated every result; the old results are archived in the repository."
);

// ================================================================ 7. Attacks
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Six attacks, from one step to black-box", { placeholder: "title" });

card(s, M, 1.5, 5.75, 2.2);
s.addText("Gradient attacks  ·  white-box", { x: M + 0.3, y: 1.68, w: 5.1, h: 0.35, isTextBox: true,
  fontSize: 15, bold: true, color: RED, margin: 0 });
bullets(s, [
  "FGSM: one big step (the only one the detector trains on)",
  "PGD and BIM: ten small steps",
  "MI-FGSM: ten steps with momentum",
  "APGD-CE: adapts its own step size",
], M + 0.3, 2.08, 5.1, 1.55, 13);

card(s, M, 3.85, 5.75, 1.2);
s.addText("Square  ·  black-box", { x: M + 0.3, y: 4.0, w: 5.1, h: 0.35, isTextBox: true,
  fontSize: 15, bold: true, color: AMBER, margin: 0 });
s.addText("Never sees a gradient: random square patches, 500 queries.",
  { x: M + 0.3, y: 4.38, w: 5.1, h: 0.55, isTextBox: true, fontSize: 13, color: MUTED, margin: 0 });

card(s, M, 5.2, 5.75, 1.45, SURFACE);
s.addText("Epsilon = 2, 4 and 8 / 255", { x: M + 0.3, y: 5.36, w: 5.1, h: 0.35, isTextBox: true,
  fontSize: 15, bold: true, color: NAVY, margin: 0 });
s.addText("At most 2, 4 or 8 grey levels of change per pixel: invisible to the eye.",
  { x: M + 0.3, y: 5.74, w: 5.1, h: 0.75, isTextBox: true, fontSize: 13, color: MUTED, margin: 0 });

s.addImage({ path: FIG("fig5_attack_example.png"), x: M + 6.1, y: 2.4, w: 5.85, h: 5.85 / 2.027 });
s.addText("PGD at 8/255 on the final classifier: FAKE becomes REAL",
  { x: M + 6.1, y: 5.4, w: 5.85, h: 0.4, isTextBox: true, fontSize: 13, color: MUTED,
    align: "center", margin: 0 });
s.addNotes(
  "We use six attacks. FGSM takes one big step; it is the only attack our detector ever trains on.\n" +
  "PGD, BIM, MI-FGSM and APGD are stronger iterative attacks, each changing the optimiser in a different way.\n" +
  "Square is the important test: it is black-box, never uses a gradient, and produces sparse coloured patches instead of smooth noise.\n" +
  "On the right, PGD at eight grey levels flips our classifier from FAKE to REAL, and the two images look identical."
);

// ================================================================ 8. Accuracy vs robustness
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Result 1: higher accuracy bought no robustness", { placeholder: "title" });
s.addImage({ path: FIG("fig7_accuracy_vs_robustness.png"), x: M, y: 1.55, w: 7.6, h: 7.6 / 2.148 });

stat(s, M + 7.9, 1.55, 4.03, "97.36%", "final classifier, clean (CNN 94.53%)", BLUE);
stat(s, M + 7.9, 3.2, 1.95, "0.00%", "under PGD at 2/255", RED);
stat(s, M + 9.98, 3.2, 1.95, "51.65%", "CNN, same attack", GREEN);

card(s, M, 5.3, W - 2 * M, 1.35, SURFACE);
s.addText("Every attacked CLIP variant, including a partly fine-tuned encoder at 97.80%, fell to 3.10% or below under PGD at 2/255. On unseen generators every model is near chance (final classifier 53.29%). The attack cannot be withstood, so it has to be recognised.",
  { x: M + 0.35, y: 5.47, w: 11.2, h: 1.05, isTextBox: true, fontSize: 14, color: NAVY, margin: 0 });
s.addNotes(
  "Our first result answers RQ1, and the answer is no.\n" +
  "We raised clean accuracy from about 95 to 97.36 percent, well above the CNN's 94.53.\n" +
  "But PGD at just two grey levels still drives it to zero. Every CLIP variant we attacked, including a fine-tuned one, stayed at 3.1 percent or below, while the CNN kept about half its accuracy.\n" +
  "A likely explanation is that the two classes sit very close together in CLIP's embedding space. Since the attack cannot be withstood, the rest of the project is about recognising it."
);

// ================================================================ 9. Detector
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Main result: the attack is recognisable from one image", { placeholder: "title" });
s.addImage({ path: FIG("fig2_detector_unseen_attacks.png"), x: M, y: 1.55, w: 7.1, h: 7.1 / 1.772 });

card(s, M + 7.4, 1.55, 4.53, 1.9);
s.addText("Detector v2-LR: 11 features", { x: M + 7.7, y: 1.72, w: 4.0, h: 0.35,
  isTextBox: true, fontSize: 15, bold: true, color: BLUE, margin: 0 });
s.addText("How much the classifier's output and CLIP embedding move when the image is mildly re-compressed, blurred or resized. No original image needed.",
  { x: M + 7.7, y: 2.1, w: 4.0, h: 1.2, isTextBox: true, fontSize: 13, color: MUTED, margin: 0 });

stat(s, M + 7.4, 3.6, 2.2, "≥ 99.28%", "of 5 unseen attacks caught", GREEN);
stat(s, M + 9.73, 3.6, 2.2, "1.59%", "false alarms on clean images", NAVY);

card(s, M, 5.6, W - 2 * M, 1.05, SURFACE);
s.addText("Trained on FGSM only, matched threshold, mean over 3 data splits. The earlier 4-feature detector caught only 77.01% of FGSM at 8/255 on this classifier: its probabilities are saturated, so v2-LR reads the logit and the embedding instead.",
  { x: M + 0.35, y: 5.72, w: 11.2, h: 0.85, isTextBox: true, fontSize: 13, color: NAVY, margin: 0 });
s.addNotes(
  "This is the main result, for RQ2. Our detector asks a different question: has this image been attacked?\n" +
  "It re-runs the classifier on slightly re-compressed, blurred and resized copies of the image and measures how much things move. Attack noise is fragile, so attacked images move a lot.\n" +
  "Trained only on FGSM, it catches at least 99.28 percent of successful attacks from five methods it never saw, including the black-box Square attack, at a 1.59 percent false-alarm rate, over three data splits.\n" +
  "Our first detector did worse on this classifier, and a likely explanation is that the classifier is so confident its probabilities barely move; v2 reads the logit and the embedding instead.\n" +
  "I want to be careful here: the perfect numbers on this chart hold for clean CIFAKE images and an attacker who ignores the detector. The next two slides show what happens otherwise."
);

// ================================================================ 10. Scope
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Scope: native 32x32 images only", { placeholder: "title" });
s.addImage({ path: FIG("fig8_false_alarms_processed.png"), x: M, y: 1.45, w: 7.3, h: 7.3 / 1.432 });

stat(s, M + 7.6, 1.55, 2.1, "30–41%", "resized clean images flagged", RED);
stat(s, M + 9.83, 1.55, 2.1, "≤ 100%", "downscaled photographs flagged", RED);

card(s, M + 7.6, 3.25, 4.33, 1.75);
s.addText("A threshold trade-off", { x: M + 7.9, y: 3.42, w: 3.8, h: 0.35, isTextBox: true,
  fontSize: 14, bold: true, color: AMBER, margin: 0 });
s.addText("32→24→32 resize: 35.01% flagged at the matched threshold, 2.02% at 0.5. But 0.5 lets 29.49% of an adaptive attack through, against 5.13%.",
  { x: M + 7.9, y: 3.8, w: 3.8, h: 1.1, isTextBox: true, fontSize: 13, color: MUTED, margin: 0 });

card(s, M + 7.6, 5.15, 4.33, 1.5, SURFACE);
s.addText("A likely explanation: the features measure lost fine detail, which resampling also causes. Two retrained detectors (v3, v4) did not fix it.",
  { x: M + 7.9, y: 5.3, w: 3.8, h: 1.2, isTextBox: true, fontSize: 13, color: NAVY, margin: 0 });
s.addNotes(
  "This slide is the most important limit. Every image here is clean, and we ask how often the detector wrongly calls it attacked.\n" +
  "JPEG re-saves are fine. Resizing is not: 30 to 41 percent of resized clean CIFAKE images are flagged at our default threshold, and downscaled photographs from GenImage or Food-101 are flagged almost always.\n" +
  "A likely explanation is that the detector measures how much fine detail a re-save removes, and shrinking an image leaves that kind of detail too. We tried two retrained detectors and neither removed it.\n" +
  "The 0.5 threshold looks better on resized images, 2 percent, but it is also the threshold the adaptive attack beats. So we keep the matched threshold and state the scope: native 32 by 32 images only."
);

// ================================================================ 11. Adaptive attacks
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Attacks aimed at the detector itself", { placeholder: "title" });
s.addImage({ path: FIG("fig9_adaptive_attacks.png"), x: M, y: 1.55, w: 7.6, h: 7.6 / 2.068 });

stat(s, M + 7.9, 1.55, 4.03, "≤ 0.21%", "10-step detector-aware attack gets past both", GREEN);
stat(s, M + 7.9, 3.2, 1.95, "5.13%", "100-step orthogonal, matched", AMBER);
stat(s, M + 9.98, 3.2, 1.95, "29.49%", "same attack, 0.5 threshold", RED);

card(s, M, 5.45, W - 2 * M, 1.2, SURFACE);
s.addText("The orthogonal attack (Bryniarski et al.) ran on 78 images, so its 95% intervals are wide: 2.01–12.46% and 20.52–40.38%. Simply re-saving a PGD image as JPEG also gets 5.17% past both. The detector is one layer of defence, not a guarantee.",
  { x: M + 0.35, y: 5.6, w: 11.2, h: 0.95, isTextBox: true, fontSize: 14, color: NAVY, margin: 0 });
s.addNotes(
  "RQ3. A detector tested only against attackers who ignore it proves little, so we attacked ours directly.\n" +
  "A 10-step attack that adds the detector's score to its objective almost never works: at most 0.21 percent of images get past both the classifier and the detector. It can fool one or the other, but rarely both.\n" +
  "A stronger, 100-step attack that projects one gradient orthogonal to the other does work on some images: 5.13 percent at our default threshold, 29.49 percent at 0.5.\n" +
  "These are on 78 images, so the confidence intervals are wide, and a longer attack might do better. Our honest conclusion: detection is one layer of defence, not a guarantee."
);

// ================================================================ 12. JPEG defence
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("A JPEG defence works, until the attacker adapts", { placeholder: "title" });
s.addImage({ path: FIG("fig4_jpeg_defence.png"), x: M, y: 1.5, w: 6.7, h: 6.7 / 1.351 });

card(s, M + 7.0, 1.55, 4.93, 1.6);
s.addText("Against an unaware attacker", { x: M + 7.3, y: 1.73, w: 4.35, h: 0.35,
  isTextBox: true, fontSize: 14, bold: true, color: GREEN, margin: 0 });
s.addText("Re-saving at JPEG quality 75 restores PGD accuracy from 0.00% to 90.90–96.85%, at no cost on clean images (96.90% to 97.00%).",
  { x: M + 7.3, y: 2.11, w: 4.35, h: 0.95, isTextBox: true, fontSize: 13, color: MUTED, margin: 0 });

card(s, M + 7.0, 3.3, 4.93, 1.6);
s.addText("Against an attacker who knows (BPDA)", { x: M + 7.3, y: 3.48, w: 4.35, h: 0.35,
  isTextBox: true, fontSize: 14, bold: true, color: AMBER, margin: 0 });
s.addText("Holds at 2/255 (96.10%), breaks at 8/255 (51.30%).",
  { x: M + 7.3, y: 3.86, w: 4.35, h: 0.9, isTextBox: true, fontSize: 13, color: MUTED, margin: 0 });

card(s, M + 7.0, 5.05, 4.93, 1.6, SURFACE);
s.addText("The detector still fires", { x: M + 7.3, y: 5.23, w: 4.35, h: 0.35, isTextBox: true,
  fontSize: 14, bold: true, color: NAVY, margin: 0 });
s.addText("v2-LR flags 99.9–100% of these adaptive images. This attack targets the defence, not the detector.",
  { x: M + 7.3, y: 5.61, w: 4.35, h: 0.9, isTextBox: true, fontSize: 13, color: MUTED, margin: 0 });
s.addNotes(
  "Finally, a simple defence. Re-saving the image as a JPEG restores the classifier from zero to between 91 and 97 percent, and costs nothing on clean images.\n" +
  "But that assumes the attacker does not know. Attacking straight through the JPEG step, the defence holds at the smallest budget and breaks at the largest, 51.3 percent.\n" +
  "Our detector still flags nearly all of those images, but remember that this attack was aimed at the defence, not at the detector."
);

// ================================================================ 13. Prototype
pres.addSection({ title: "Closing" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Closing" });
s.addText("A working prototype", { placeholder: "title" });
s.addImage({ path: ASSET("app_analyze.png"), x: M, y: 1.75, w: 5.85, h: 5.85 / 2.19 });
s.addImage({ path: ASSET("app_attack.png"), x: M + 6.1, y: 1.75, w: 5.85, h: 5.85 / 2.19 });
s.addText("Analyze: classifier, CNN and detector on one image",
  { x: M, y: 4.65, w: 5.85, h: 0.35, isTextBox: true, fontSize: 14, bold: true, color: NAVY,
    align: "center", margin: 0 });
s.addText("Attack demo: the verdict flips, the detector catches it",
  { x: M + 6.1, y: 4.65, w: 5.85, h: 0.35, isTextBox: true, fontSize: 14, bold: true, color: NAVY,
    align: "center", margin: 0 });
card(s, M, 5.25, W - 2 * M, 1.5, SURFACE);
s.addText("A Streamlit app built on the project's own code. Choose the detector (v2-LR or v3) and its threshold, toggle the JPEG defence, and run any of the six attacks live. A scope note states where the detector can and cannot be trusted, with numbers read from the results.",
  { x: M + 0.35, y: 5.48, w: 11.2, h: 1.1, isTextBox: true, fontSize: 15, color: NAVY, margin: 0 });
s.addNotes(
  "We also built a prototype so the method can be shown, not just described.\n" +
  "On the left you choose an image and see three verdicts: our classifier, the CNN, and the attack detector.\n" +
  "On the right is a live attack: the verdict flips from FAKE to REAL, and the detector catches it.\n" +
  "The app also states its own limits, including the resized-image problem and the adaptive attack, so it does not oversell itself."
);

// ================================================================ 14. Conclusion
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Closing" });
s.addText("Conclusion", { placeholder: "title" });

card(s, M, 1.5, 3.85, 2.6);
s.addText("What we found", { x: M + 0.28, y: 1.68, w: 3.3, h: 0.35, isTextBox: true,
  fontSize: 15, bold: true, color: BLUE, margin: 0 });
bullets(s, [
  "97.36% accuracy, no robustness",
  "Attacks recognisable from one image: at least 99.28% of 5 unseen attacks, 1.59% false alarms",
  "Stable over 3 data splits",
], M + 0.28, 2.1, 3.3, 1.9, 13);

card(s, M + 4.15, 1.5, 3.85, 2.6);
s.addText("Limitations", { x: M + 4.43, y: 1.68, w: 3.3, h: 0.35, isTextBox: true,
  fontSize: 15, bold: true, color: AMBER, margin: 0 });
bullets(s, [
  "Native 32x32 images only",
  "Evaded by a 100-step orthogonal attack: 5.13% / 29.49%",
  "One backbone family, small adaptive samples",
], M + 4.43, 2.1, 3.3, 1.9, 13);

card(s, M + 8.3, 1.5, 3.63, 2.6);
s.addText("Future work", { x: M + 8.58, y: 1.68, w: 3.1, h: 0.35, isTextBox: true,
  fontSize: 15, bold: true, color: GREEN, margin: 0 });
bullets(s, [
  "Features that ignore resampling",
  "Train on adaptive examples",
  "Joint attacks on detector + defence",
  "Adversarially fine-tuned CLIP",
], M + 8.58, 2.1, 3.1, 1.9, 13);

card(s, M, 4.4, W - 2 * M, 2.0, SURFACE);
s.addText("The answer to our main question", { x: M + 0.35, y: 4.6, w: 11.2, h: 0.35,
  isTextBox: true, fontSize: 16, bold: true, color: NAVY, margin: 0 });
s.addText("A stronger CLIP classifier did not resist attack, but the attack can be recognised from the attacked image alone, on native 32x32 images, at a measured false-alarm rate. Detection is a useful layer of defence, not a guarantee.",
  { x: M + 0.35, y: 5.03, w: 11.2, h: 1.2, isTextBox: true, fontSize: 16, color: NAVY, margin: 0 });
s.addNotes(
  "To summarise. RQ1: no. Higher accuracy did not bring robustness; our 97.36 percent classifier falls to zero under the smallest attack.\n" +
  "RQ2: yes, within a measured scope. The detector catches at least 99.28 percent of five unseen attacks at 1.59 percent false alarms, but only on native 32 by 32 images.\n" +
  "RQ3: partly. It resists a 10-step attack aimed at it, and a 100-step orthogonal attack gets 5 to 29 percent past, depending on the threshold.\n" +
  "So our conclusion is that detection is worth having, but it is one layer of defence, not a guarantee."
);

// ================================================================ 15. Thank you
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Closing" });
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions?", { x: M, y: 4.2, w: 6.0, h: 0.6, isTextBox: true, fontSize: 24,
  color: "93C5FD", margin: 0 });
s.addText([
  { text: "Marwan Shafi  ·  Anamika Ajith Kumar", options: { breakLine: true } },
  { text: "Supervisor: Dr. Bhoopesh Singh Bhati", options: { breakLine: true } },
  { text: "IIIT Sonepat  ·  Department of Computer Science and Engineering", options: {} },
], { x: M, y: 5.3, w: 9.0, h: 1.3, isTextBox: true, fontSize: 15, color: "CBD5E1",
     lineSpacing: 22, margin: 0 });
s.addNotes(
  "Thank you for listening. We are happy to take questions.\n" +
  "Likely questions and short answers:\n" +
  "Does it work on ordinary photos? No: it is built for native 32 by 32 images, and shrunk photos cause false alarms. That is our main stated limit.\n" +
  "Can it be beaten? Yes: a 100-step orthogonal attack gets 5.13 percent past at our threshold, measured on 78 images.\n" +
  "Why not use the 0.5 threshold? It has fewer false alarms on resized images but lets 29.49 percent of that attack through.\n" +
  "All code, results and figures are in the repository, and every number in these slides is read from a results file."
);

(async () => {
  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require("./apply_theme.js");
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
})();
