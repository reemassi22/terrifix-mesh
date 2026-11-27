// Server-sent events parser for OpenAI-style chat streams (no DOM, so Node can test it).
// Network chunks don't respect boundaries: an event, or a multi-byte character,
// can be split across chunks. So decode with {stream: true} and buffer any
// incomplete event until the rest arrives.

/**
 * @param {(msg: {type: "delta", text: string} | {type: "done"} |
 *               {type: "error", error: {message: string, code?: string}}) => void} onMessage
 */
export function createStreamParser(onMessage) {
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  function drain() {
    // Events end with a blank line. Accept \n\n and \r\n\r\n.
    buffer = buffer.replace(/\r\n/g, "\n");
    let end;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const event = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const data = event
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).replace(/^ /, ""))
        .join("\n");
      if (data) interpret(data, onMessage);   // comments (": ping") and blanks are ignored
    }
  }

  return {
    /** Feed one chunk of bytes from response.body. */
    push(bytes) {
      buffer += decoder.decode(bytes, { stream: true });
      drain();
    },
    /** Call when the stream closes; flushes anything left in the decoder. */
    end() {
      buffer += decoder.decode();
      drain();
    },
  };
}

/** Turn one event's data into a message for the UI. */
export function interpret(data, onMessage) {
  if (data === "[DONE]") {
    onMessage({ type: "done" });
    return;
  }
  let obj;
  try {
    obj = JSON.parse(data);
  } catch {
    onMessage({ type: "error", error: { message: "Malformed event from server." } });
    return;
  }
  if (obj.error) {
    // The gateway sends this if vLLM fails after the stream started.
    onMessage({ type: "error", error: obj.error });
    return;
  }
  const text = obj.choices?.[0]?.delta?.content;
  if (text) onMessage({ type: "delta", text });   // role-only and empty chunks carry no text
}
