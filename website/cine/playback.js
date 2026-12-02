"use strict";

const cineFrameInterval = 1000 / 30;

function cineFrameCount(shape) {
  return Math.max(...shape);
}

function cineSliceIndex(position, count, size) {
  return count === 1 ? 0 : Math.round(position * (size - 1) / (count - 1));
}

function createCinePlayback(draw, onStatus, onError) {
  let count = 0;
  let position = 0;
  let direction = 1;
  let playing = false;
  let animation;
  let nextFrame;

  function pause() {
    if (!playing) return;
    playing = false;
    cancelAnimationFrame(animation);
    onStatus(false);
  }

  function advance(now) {
    if (!playing) return;
    try {
      if (now >= nextFrame) {
        if (position + direction < 0 || position + direction >= count) direction *= -1;
        const next = position + direction;
        draw(next);
        position = next;
        nextFrame = Math.max(nextFrame + cineFrameInterval, now);
      }
      animation = requestAnimationFrame(advance);
    } catch (error) {
      pause();
      onError(error);
    }
  }

  return {
    get playing() { return playing; },
    get position() { return position; },
    reset(frameCount, start) {
      pause();
      count = frameCount;
      position = start;
      direction = 1;
    },
    play() {
      if (playing || count < 2 || document.hidden) return;
      playing = true;
      nextFrame = performance.now() + cineFrameInterval;
      onStatus(true);
      animation = requestAnimationFrame(advance);
    },
    pause,
  };
}
