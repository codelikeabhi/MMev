// Keep FFmpeg in an isolated worker. Only a user-supplied in-memory file is visible.
import createCore from "./media/ffmpeg-core.js";
const demux = {
  tiff: "tiff_pipe",
  tif: "tiff_pipe",
  aiff: "aiff",
  aif: "aiff",
  aac: "aac",
  m4a: "mov",
  wav: "wav",
  mp3: "mp3",
  ogg: "ogg",
  opus: "ogg",
  flac: "flac",
  weba: "matroska",
  mp4: "mov",
  mov: "mov",
  avi: "avi",
  webm: "matroska",
  wmv: "asf",
  flv: "flv",
  mpeg: "mpeg",
  mpg: "mpeg",
  "3gp": "mov",
  "3gpp": "mov",
  l16: "s16be",
  alaw: "alaw",
  mulaw: "mulaw",
  ulaw: "mulaw",
};
self.onmessage = async ({ data: { file, ext, mode, rate } }) => {
  try {
    const ff = await createCore();
    ff.FS.writeFile("input", new Uint8Array(await file.arrayBuffer()));
    const raw = ["l16", "alaw", "mulaw", "ulaw"].includes(ext);
    const args = [
      "-hide_banner",
      "-loglevel",
      "error",
      "-protocol_whitelist",
      "file",
      "-f",
      demux[ext],
      ...(raw ? ["-ar", String(rate), "-ac", "1"] : []),
      "-i",
      "input",
    ];
    const sound = mode === "audio";
    ff.setTimeout(30000);
    const status = ff.exec(
      ...args,
      ...(sound
        ? [
            "-vn",
            "-t",
            "30",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "sound",
          ]
        : [
            "-an",
            "-t",
            "30",
            "-vf",
            "select='isnan(prev_selected_t)+gte(t-prev_selected_t,1)',scale=512:512:force_original_aspect_ratio=decrease",
            "-vsync",
            "vfr",
            "-frames:v",
            "8",
            "frame%d.png",
          ]),
    );
    if (status)
      throw new Error(
        "The file could not be decoded. Check its format and contents.",
      );
    const values = [];
    if (sound) values.push(ff.FS.readFile("sound"));
    else
      for (let i = 1; i <= 8; i++) {
        const path = "frame" + i + ".png";
        if (!ff.FS.analyzePath(path).exists) break;
        values.push(ff.FS.readFile(path));
      }
    if (!values.length) throw new Error("No usable frames in this file.");
    self.postMessage(
      { values },
      values.map((x) => x.buffer),
    );
  } catch (e) {
    self.postMessage({ error: e.message });
  }
};
