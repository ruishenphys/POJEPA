/* Single registry of the site's sections. Order = order in the top nav and on the landing page.
   status: ok (content ready) | wip (in progress) | soon (placeholder). thumb: 16:10 image under assets/media/<id>/.
   To add a section: python3 scripts/site/new_section.py <id> "<English title>" "<中文标题>"  (see README.md). */
window.SITE = window.SITE || {};
SITE.sections = [
  { id: "method",     href: "method/index.html",     status: "soon", thumb: "" },
  { id: "dataset",    href: "dataset/index.html",    status: "wip",  thumb: "assets/media/home/dataset_card.svg" },
  { id: "simulator",  href: "simulator/index.html",  status: "wip",  thumb: "assets/media/simulator/thumb.png" },
  { id: "exam",       href: "exam/index.html",       status: "wip",  thumb: "assets/media/home/exam_card.png" },
  { id: "results",    href: "results/index.html",    status: "soon", thumb: "" },
  { id: "action-use", href: "action-use/index.html", status: "soon", thumb: "" },
  { id: "ablations",  href: "ablations/index.html",  status: "soon", thumb: "" }
];
