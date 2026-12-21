import { FileImage, Film, Replace, Upload } from "lucide-react";
import { useRef, useState } from "react";
import {
  MAX_IMAGE_SIZE_BYTES,
  MAX_VIDEO_SIZE_BYTES,
  MAX_VIDEO_DURATION_SECONDS,
  formatBytes,
} from "../../utils";

export function MediaInput({
  mode,
  selected,
  submitting,
  onSelect,
}: {
  mode: "image" | "video";
  selected: boolean;
  submitting: boolean;
  onSelect: (file: File) => void;
}) {
  const picker = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const image = mode === "image";
  const Icon = image ? FileImage : Film;
  const choose = (file?: File) => {
    setDragging(false);
    if (file && !submitting) onSelect(file);
  };
  return (
    <div
      className="media-drop"
      data-dragging={dragging}
      data-selected={selected}
      onDragOver={(event) => {
        event.preventDefault();
        if (!submitting) setDragging(true);
      }}
      onDragLeave={(event) => {
        if (!(
          event.relatedTarget instanceof Node &&
          event.currentTarget.contains(event.relatedTarget)
        ))
          setDragging(false);
      }}
      onDrop={(event) => {
        event.preventDefault();
        choose(event.dataTransfer.files[0]);
      }}
      onPaste={(event) => {
        const file = event.clipboardData.files[0];
        if (file) {
          event.preventDefault();
          choose(file);
        }
      }}
    >
      <input
        ref={picker}
        type="file"
        aria-label={`Upload ${mode} file`}
        accept={
          image ? "image/jpeg,image/png,image/webp" : "video/mp4,video/webm"
        }
        disabled={submitting}
        className="sr-only"
        tabIndex={-1}
        onChange={(event) => {
          choose(event.target.files?.[0]);
          event.target.value = "";
        }}
      />
      {!selected && (
        <span className="media-symbol">
          <Icon size={26} aria-hidden="true" />
        </span>
      )}
      <strong>
        {selected
          ? `Selected ${mode}`
          : image
            ? "Drag and drop an image here, or choose a file"
            : "Drag and drop a video here, or choose a file"}
      </strong>
      {!selected && (
        <span className="analysis-hint">
          {image
            ? `JPEG, PNG or WebP · Up to ${formatBytes(MAX_IMAGE_SIZE_BYTES)}`
            : `MP4 or WebM · Up to ${formatBytes(MAX_VIDEO_SIZE_BYTES)} · ${MAX_VIDEO_DURATION_SECONDS} seconds`}
        </span>
      )}
      <button
        type="button"
        disabled={submitting}
        onClick={() => picker.current?.click()}
      >
        {selected ? (
          <Replace size={16} aria-hidden="true" />
        ) : (
          <Upload size={16} aria-hidden="true" />
        )}
        {selected ? "Replace" : "Select"} {mode}
      </button>
    </div>
  );
}
