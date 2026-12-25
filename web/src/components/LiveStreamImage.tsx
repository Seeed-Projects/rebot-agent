import React, { useEffect, useRef, useState } from "react";

interface LiveStreamImageProps {
  src: string;
  alt: string;
  className?: string;
}

function concatBytes(a: Uint8Array, b: Uint8Array): Uint8Array {
  if (a.length === 0) return b;
  if (b.length === 0) return a;
  const out = new Uint8Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}

function indexOfSequence(haystack: Uint8Array, needle: Uint8Array, fromIndex = 0): number {
  const limit = haystack.length - needle.length;
  for (let i = Math.max(0, fromIndex); i <= limit; i++) {
    let matched = true;
    for (let j = 0; j < needle.length; j++) {
      if (haystack[i + j] !== needle[j]) {
        matched = false;
        break;
      }
    }
    if (matched) return i;
  }
  return -1;
}

const BOUNDARY_BYTES = new TextEncoder().encode("--frame");
const HEADER_END_BYTES = new Uint8Array([13, 10, 13, 10]); // \r\n\r\n
const HEADER_DECODER = new TextDecoder("ascii");

/**
 * Leak-free MJPEG stream viewer powered by `fetch()` + `AbortController` + `ReadableStream`.
 *
 * Unlike native `<img src=".../mjpeg">`, which Chromium often fails to disconnect on React unmount
 * (exhausting the browser's 6-connection HTTP/1.1 per-host pool and freezing the whole SPA),
 * `AbortController.abort()` guarantees immediate TCP cancellation on unmount, tab switch, or camera switch.
 */
export const LiveStreamImage: React.FC<LiveStreamImageProps> = ({ src, alt, className }) => {
  const [frameUrl, setFrameUrl] = useState<string>("");
  const [streamErr, setStreamErr] = useState<string>("");
  const prevUrlRef = useRef<string>("");

  useEffect(() => {
    let disposed = false;
    let activeController: AbortController | null = null;
    let activeReader: ReadableStreamDefaultReader<Uint8Array> | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    setFrameUrl("");
    setStreamErr("");

    const setNextFrame = (jpegBytes: Uint8Array) => {
      if (disposed || jpegBytes.length === 0) return;
      const copy = new Uint8Array(jpegBytes.byteLength);
      copy.set(jpegBytes);
      const nextUrl = URL.createObjectURL(new Blob([copy], { type: "image/jpeg" }));
      const oldUrl = prevUrlRef.current;
      prevUrlRef.current = nextUrl;
      setFrameUrl(nextUrl);
      setStreamErr("");
      if (oldUrl) {
        URL.revokeObjectURL(oldUrl);
      }
    };

    const startStream = async () => {
      if (disposed) return;
      const controller = new AbortController();
      activeController = controller;
      try {
        const res = await fetch(src, {
          signal: controller.signal,
          cache: "no-store",
        });
        if (!res.ok || !res.body) {
          throw new Error(`HTTP ${res.status}`);
        }
        const reader = res.body.getReader();
        activeReader = reader;
        let buffer: Uint8Array = new Uint8Array(0);

        while (!disposed && !controller.signal.aborted) {
          const { value, done } = await reader.read();
          if (done) break;
          if (!value || value.length === 0) continue;
          buffer = concatBytes(buffer, value);

          // Cap buffer against runaway memory on malformed stream
          if (buffer.length > 4 * 1024 * 1024) {
            buffer = buffer.slice(buffer.length - 512 * 1024);
          }

          while (!disposed) {
            const bIdx = indexOfSequence(buffer, BOUNDARY_BYTES, 0);
            if (bIdx < 0) break;
            const hEnd = indexOfSequence(buffer, HEADER_END_BYTES, bIdx);
            if (hEnd < 0) break;

            const headerText = HEADER_DECODER.decode(buffer.subarray(bIdx, hEnd));
            const payloadStart = hEnd + HEADER_END_BYTES.length;
            const lenMatch = /content-length:\s*(\d+)/i.exec(headerText);

            if (lenMatch) {
              const contentLength = Number(lenMatch[1]);
              if (!Number.isFinite(contentLength) || contentLength <= 0) {
                buffer = buffer.subarray(payloadStart);
                continue;
              }
              if (buffer.length < payloadStart + contentLength) {
                break; // wait for rest of JPEG frame
              }
              const jpeg = buffer.subarray(payloadStart, payloadStart + contentLength);
              setNextFrame(jpeg);
              buffer = buffer.subarray(payloadStart + contentLength);
            } else {
              const nextBoundary = indexOfSequence(buffer, BOUNDARY_BYTES, payloadStart);
              if (nextBoundary < 0) {
                break; // wait for next boundary
              }
              let payloadEnd = nextBoundary;
              if (payloadEnd >= 2 && buffer[payloadEnd - 2] === 13 && buffer[payloadEnd - 1] === 10) {
                payloadEnd -= 2;
              }
              if (payloadEnd > payloadStart) {
                setNextFrame(buffer.subarray(payloadStart, payloadEnd));
              }
              buffer = buffer.subarray(nextBoundary);
            }
          }
        }
      } catch (err) {
        if (disposed || controller.signal.aborted) {
          return;
        }
        setStreamErr(String(err));
      } finally {
        if (activeReader) {
          void activeReader.cancel().catch(() => {});
          activeReader = null;
        }
        if (activeController === controller) {
          activeController = null;
        }
        if (!disposed) {
          retryTimer = setTimeout(() => {
            void startStream();
          }, 700);
        }
      }
    };

    void startStream();

    return () => {
      disposed = true;
      if (retryTimer !== null) {
        clearTimeout(retryTimer);
        retryTimer = null;
      }
      if (activeController) {
        activeController.abort();
        activeController = null;
      }
      if (activeReader) {
        void activeReader.cancel().catch(() => {});
        activeReader = null;
      }
      if (prevUrlRef.current) {
        URL.revokeObjectURL(prevUrlRef.current);
        prevUrlRef.current = "";
      }
    };
  }, [src]);

  if (!frameUrl) {
    return (
      <div className="flex min-h-[180px] w-full items-center justify-center rounded bg-black/80 px-3 text-[11px] text-slate-400">
        {streamErr ? `实时画面连接重试中 (${streamErr})...` : "正在连接实时画面..."}
      </div>
    );
  }

  return <img src={frameUrl} alt={alt} className={className} />;
};
