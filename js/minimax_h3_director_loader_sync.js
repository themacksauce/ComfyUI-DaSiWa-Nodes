// Mirror MiniMaxH3 Director timeline uploads onto wired LoadImage / LoadVideo /
// LoadAudio nodes so Comfy Cloud can stage hashed assets before the worker runs.
// Local graphs with unwired sockets are left untouched. Unrecognized origins
// (image processors, missing links) are skipped without throwing.

export const CONTINUITY_START_VIDEO_SOCKET = "continuity_start_video";

export const EXTERNAL_MEDIA_SOCKETS = [
  "first_frame_image", "last_frame_image",
  "ref_image_1", "ref_image_2", "ref_image_3", "ref_image_4", "ref_image_5",
  "ref_image_6", "ref_image_7", "ref_image_8", "ref_image_9",
  "ref_video_1", "ref_video_2", "ref_video_3",
  "ref_audio_1", "ref_audio_2", "ref_audio_3",
  CONTINUITY_START_VIDEO_SOCKET,
];

const LOADER_WIDGETS = {
  LoadImage: ["image"],
  LoadVideo: ["file", "video"],
  LoadAudio: ["audio"],
};

const SWITCH_TYPES = new Set(["ComfySwitchNode"]);
const BOOLEAN_TYPES = new Set(["PrimitiveBoolean"]);

function nodeType(node) {
  return node?.comfyClass || node?.type || "";
}

function graphLink(graph, linkId) {
  if (linkId == null || !graph?.links) return null;
  const links = graph.links;
  if (typeof links.get === "function") return links.get(Number(linkId)) || links.get(linkId) || null;
  return links[linkId] || links[Number(linkId)] || null;
}

function originNode(graph, input) {
  const link = graphLink(graph, input?.link);
  if (!link) return null;
  const originId = link.origin_id ?? link.originId;
  if (originId == null) return null;
  return graph.getNodeById?.(originId) || graph._nodes_by_id?.[originId] || null;
}

function inputByName(node, name) {
  return node?.inputs?.find(input => input?.name === name) || null;
}

function widgetByNames(node, names) {
  for (const name of names) {
    const widget = node?.widgets?.find(item => item?.name === name);
    if (widget) return widget;
  }
  return null;
}

function setWidgetValue(widget, value) {
  if (!widget || widget.value === value) return;
  if (Array.isArray(widget.options?.values) && typeof value === "string" && !widget.options.values.includes(value)) {
    widget.options.values = [...widget.options.values, value];
  }
  widget.value = value;
  try { widget.callback?.(value); } catch { /* combo refresh must not break queueing */ }
}

function enabledItems(items) {
  return (Array.isArray(items) ? items : []).filter(item => item && item.enabled !== false && typeof item.value === "string" && item.value);
}

function bySlot(items) {
  return items.slice().sort((a, b) => (Number(a.slot ?? a.order ?? 0) - Number(b.slot ?? b.order ?? 0)) || (Number(a.order ?? 0) - Number(b.order ?? 0)));
}

function imageAtSlot(images, slot) {
  return images.find(item => Number(item.slot) === slot) || null;
}

export function continuityStartVideoFilename(continuity) {
  if (!continuity || continuity.source_kind !== "video" || !continuity.source_video_id) return null;
  const filename = continuity.source_video?.filename;
  return typeof filename === "string" && filename ? filename : null;
}

export function socketFilenames(mode, items, continuity = null) {
  const assigned = Object.fromEntries(EXTERNAL_MEDIA_SOCKETS.map(name => [name, null]));
  const active = enabledItems(items);
  const images = bySlot(active.filter(item => item.type === "image"));
  const videos = bySlot(active.filter(item => item.type === "video"));
  const audios = bySlot(active.filter(item => item.type === "audio"));

  if (mode === "I2VA") {
    assigned.first_frame_image = imageAtSlot(images, 0)?.value || images[0]?.value || null;
  } else if (mode === "FL2VA") {
    assigned.first_frame_image = imageAtSlot(images, 0)?.value || null;
    assigned.last_frame_image = imageAtSlot(images, 1)?.value || null;
  } else if (mode === "L2VA") {
    assigned.last_frame_image = imageAtSlot(images, 1)?.value || imageAtSlot(images, 0)?.value || images[0]?.value || null;
  } else if (mode === "Image Inpaint") {
    assigned.first_frame_image = imageAtSlot(images, 0)?.value || images[0]?.value || null;
  } else if (mode === "REF2VA") {
    images.slice(0, 9).forEach((item, index) => { assigned[`ref_image_${index + 1}`] = item.value; });
    videos.slice(0, 3).forEach((item, index) => { assigned[`ref_video_${index + 1}`] = item.value; });
    audios.slice(0, 3).forEach((item, index) => { assigned[`ref_audio_${index + 1}`] = item.value; });
  }
  assigned[CONTINUITY_START_VIDEO_SOCKET] = continuityStartVideoFilename(continuity);
  return assigned;
}

function loaderFromNode(node) {
  const type = nodeType(node);
  const widgets = LOADER_WIDGETS[type];
  if (!widgets) return null;
  const widget = widgetByNames(node, widgets);
  return widget ? { node, widget } : null;
}

function booleanFromSwitch(graph, switchNode) {
  const origin = originNode(graph, inputByName(switchNode, "switch"));
  if (!origin || !BOOLEAN_TYPES.has(nodeType(origin))) return null;
  const widget = widgetByNames(origin, ["value", "boolean"]);
  return widget ? { node: origin, widget } : null;
}

function resolveLoaderChain(graph, director, socketName) {
  const origin = originNode(graph, inputByName(director, socketName));
  if (!origin) return null;
  const direct = loaderFromNode(origin);
  if (direct) return { loader: direct, gate: null };
  if (!SWITCH_TYPES.has(nodeType(origin))) return null;

  const trueLoader = loaderFromNode(originNode(graph, inputByName(origin, "on_true")));
  const falseLoader = loaderFromNode(originNode(graph, inputByName(origin, "on_false")));
  const loader = trueLoader || falseLoader;
  if (!loader) return null;
  return {
    loader,
    gate: {
      boolean: booleanFromSwitch(graph, origin),
      activeWhen: Boolean(trueLoader),
    },
  };
}

export function syncDirectorExternalLoaders(director, graph, mode, items, continuity = null) {
  if (!director || !graph) return;
  let filenames;
  try {
    filenames = socketFilenames(mode, items, continuity);
  } catch {
    return;
  }
  for (const socketName of EXTERNAL_MEDIA_SOCKETS) {
    try {
      const chain = resolveLoaderChain(graph, director, socketName);
      if (!chain) continue;
      const filename = filenames[socketName];
      if (filename) setWidgetValue(chain.loader.widget, filename);
      if (chain.gate?.boolean) {
        const on = Boolean(filename);
        setWidgetValue(chain.gate.boolean.widget, chain.gate.activeWhen ? on : !on);
      }
    } catch {
      // Unwired sockets and unexpected node types must never break the Director UI.
    }
  }
}

export function syncAllDirectorExternalLoaders(rootGraph) {
  const seen = new Set();
  const visit = graph => {
    if (!graph || seen.has(graph)) return;
    seen.add(graph);
    for (const node of graph._nodes || []) {
      if (nodeType(node) === "MiniMaxH3Director") {
        try { node.__dasiwaH3SyncExternalLoaders?.(); } catch { /* keep queueing */ }
      }
      visit(node.subgraph);
    }
  };
  visit(rootGraph);
}
