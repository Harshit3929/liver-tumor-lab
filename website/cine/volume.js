"use strict";

async function loadCineVolume(scan, canvases, signal) {
  const response = await fetch(`/api/cases/${encodeURIComponent(scan.id)}/cine-volume`, { signal });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || "The scan could not be buffered.");
  }
  const shape = response.headers.get("X-Cine-Shape")?.split(",").map(Number);
  const buffer = await response.arrayBuffer();
  if (shape?.length !== 3 || shape.some((size) => !Number.isInteger(size) || size < 2 || size > 256) ||
      shape.reduce((volume, size) => volume * size, 1) * 2 !== buffer.byteLength) {
    throw new Error("The scan buffer is incomplete.");
  }
  return createCineVolume(scan, shape, new Uint16Array(buffer), canvases);
}

function createCineVolume(scan, shape, voxels, canvases) {
  const strides = [shape[1] * shape[2], shape[2], 1];
  const surfaces = canvases.map((canvas, axis) => {
    const [columnAxis, rowAxis] = [0, 1, 2].filter((index) => index !== axis);
    const width = shape[columnAxis];
    const height = shape[rowAxis];
    const physicalWidth = scan.shape[columnAxis] * scan.spacing[columnAxis];
    const physicalHeight = scan.shape[rowAxis] * scan.spacing[rowAxis];
    const aspect = physicalHeight / physicalWidth;
    const scaledWidth = Math.max(1, Math.min(width, Math.round(512 / aspect)));
    const scaledHeight = Math.max(1, Math.min(512, Math.round(scaledWidth * aspect)));
    const scratch = document.createElement("canvas");
    scratch.width = width;
    scratch.height = height;
    const context = scratch.getContext("2d");
    const image = context.createImageData(width, height);
    return {
      canvas, context, scratch, image, width, height, scaledWidth, scaledHeight,
      pixels: new Uint32Array(image.data.buffer),
      columnStride: strides[columnAxis], rowStride: strides[rowAxis],
    };
  });
  const palette = new Uint32Array(1 << 14);
  let paletteSettings = "";

  function draw(slices, { source = "prediction", level = 80, width = 300, opacity = .35 } = {}) {
    const settings = `${source},${level},${width},${opacity}`;
    const recolor = settings !== paletteSettings;
    if (recolor) {
      fillCinePalette(palette, source, level, width, opacity);
      paletteSettings = settings;
    }
    for (const [axis, surface] of surfaces.entries()) {
      if (!recolor && surface.lastSlice === slices[axis]) continue;
      surface.lastSlice = slices[axis];
      const { canvas, context, scratch, image, pixels, height, columnStride, rowStride } = surface;
      const firstRow = slices[axis] * strides[axis] + (height - 1) * rowStride;
      let pixel = 0;
      for (let row = 0; row < height; row++) {
        let voxel = firstRow - row * rowStride;
        for (let column = 0; column < surface.width; column++, voxel += columnStride) {
          pixels[pixel++] = palette[voxels[voxel]];
        }
      }
      if (canvas.width !== surface.scaledWidth || canvas.height !== surface.scaledHeight) {
        canvas.width = surface.scaledWidth;
        canvas.height = surface.scaledHeight;
      }
      context.putImageData(image, 0, 0);
      canvas.getContext("2d").drawImage(scratch, 0, 0, canvas.width, canvas.height);
    }
  }

  return {
    shape, draw,
    sourceIndex: (axis, index) => cineSliceIndex(index, shape[axis], scan.shape[axis]),
    previewIndex: (axis, index) => cineSliceIndex(index, scan.shape[axis], shape[axis]),
  };
}

function fillCinePalette(palette, source, level, width, opacity) {
  const colors = [[0, 0, 0], [.12, .80, .76], [1, .64, .20]];
  const floor = level - width / 2;
  for (let masks = 0; masks < 16; masks++) {
    const label = source === "prediction" ? masks & 3 : source === "reference" ? masks >> 2 : 0;
    const color = colors[label] || colors[0];
    const alpha = label ? opacity : 0;
    for (let code = 0; code < 1024; code++) {
      const gray = Math.max(0, Math.min(1, (code - 400 - floor) / width));
      const base = gray * (1 - alpha);
      const red = Math.floor(255 * (base + color[0] * alpha));
      const green = Math.floor(255 * (base + color[1] * alpha));
      const blue = Math.floor(255 * (base + color[2] * alpha));
      palette[masks * 1024 + code] = 0xff000000 | blue << 16 | green << 8 | red;
    }
  }
}
