/** Version of the app (dcv/__init__.py, shared with the desktop) and its build (commit · date): vite.config.ts. */
declare const __APP_VERSION__: string;
declare const __APP_BUILD__: string;
/** The CT brain network is in this build (vite.config.ts: dcv/models has the model). */
declare const __CT_BRAIN__: boolean;
declare const __MR_BRAIN__: boolean;

// Emscripten builds of the codecs (CommonJS factories, no typings of their own).
declare module "@cornerstonejs/codec-charls/decodewasmjs" {
  const factory: (opts?: object) => Promise<any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  export default factory;
}
declare module "@cornerstonejs/codec-openjpeg/decodewasmjs" {
  const factory: (opts?: object) => Promise<any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  export default factory;
}
declare module "@cornerstonejs/codec-libjpeg-turbo-8bit/decodewasmjs" {
  const factory: (opts?: object) => Promise<any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  export default factory;
}
declare module "jpeg-lossless-decoder-js" {
  export class Decoder {
    decode(buffer: ArrayBuffer, offset: number, length: number, numBytes: number): Uint8Array | Uint16Array;
  }
}
