import { beforeAll, describe, expect, spyOn, test } from 'bun:test';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';
import { Session } from '../src/index.ts';
import { generateInferenceFixtures } from './fixtures.ts';

const xorOnnx = join(dirname(fileURLToPath(import.meta.url)), '..', 'testdata', 'xor.onnx');
beforeAll(() => generateInferenceFixtures(join(import.meta.dir, '../testdata')));

describe('Session', () => {
  test('integer feeds gather embeddings and preserve integer outputs exactly', async () => {
    const session = await Session.fromPath(join(import.meta.dir, '../testdata/integer.onnx'));
    try {
      const out = await session.run({
        ids: { data: new BigInt64Array([2n, 0n]), dims: [2] },
        mask: { data: new Int32Array([1, 0]), dims: [2] },
        large: { data: new BigInt64Array([9007199254740993n]), dims: [1] },
      });
      expect(out.embedding?.data).toEqual(new Float32Array([5, 6, 1, 2]));
      expect(out.embedding?.dims).toEqual([2, 2]);
      expect(out.mask_out?.data).toEqual(new Int32Array([1, 0]));
      expect(out.large_out?.data).toEqual(new BigInt64Array([9007199254740993n]));
    } finally {
      await session.release();
    }
    await session.release();
    await expect(session.run({})).rejects.toThrow('released');
  });

  test('loads XOR I/O names and returns a [4,1] output', async () => {
    const session = await Session.fromPath(xorOnnx);
    expect(session.inputs).toEqual(['input']);
    expect(session.outputs).toEqual(['output']);

    const input = new Float32Array([0, 0, 0, 1, 1, 0, 1, 1]);
    const out = await session.run({
      input: { data: input, dims: [4, 2] },
    });
    const output = out.output;
    if (!output) throw new Error('missing output');
    expect(output.dims).toEqual([4, 1]);
    expect(output.data.length).toBe(4);
    expect([...output.data].map((v) => (Number(v) > 0.5 ? 1 : 0))).toEqual([0, 1, 1, 0]);
    for (const v of out.output?.data ?? []) {
      expect(Number.isFinite(v)).toBe(true);
    }
    await session.release();
  });

  test('fromBytes matches fromPath', async () => {
    const bytes = new Uint8Array(await Bun.file(xorOnnx).arrayBuffer());
    const session = await Session.fromBytes(bytes);
    const out = await session.run({
      input: { data: new Float32Array([0, 1]), dims: [1, 2] },
    });
    expect(out.output?.dims).toEqual([1, 1]);
    expect(Number.isFinite(out.output?.data[0])).toBe(true);
    await session.release();
  });
});

describe('Session tensor validation', () => {
  function fakeRuntimeSession(
    outputNames: string[],
    results: Record<string, ort.Tensor>,
  ): ort.InferenceSession {
    return {
      inputNames: ['input'],
      outputNames,
      run: async () => results,
      release: async () => {},
    } as unknown as ort.InferenceSession;
  }

  test('rejects feeds whose data is not float32, int32 or int64', async () => {
    const session = await Session.fromPath(xorOnnx);
    try {
      const float64 = new Float64Array([0, 1]) as unknown as Float32Array;
      await expect(session.run({ input: { data: float64, dims: [1, 2] } })).rejects.toThrow(
        'unsupported input tensor type: input',
      );
    } finally {
      await session.release();
    }
  });

  test('fails when the runtime omits a declared output', async () => {
    const create = spyOn(ort.InferenceSession, 'create').mockResolvedValue(
      fakeRuntimeSession(['present', 'absent'], {
        present: new ort.Tensor('float32', new Float32Array([1]), [1]),
      }),
    );
    try {
      const session = await Session.fromBytes(new Uint8Array());
      expect(session.outputs).toEqual(['present', 'absent']);
      await expect(session.run({})).rejects.toThrow('missing output absent');
    } finally {
      create.mockRestore();
    }
  });

  test('rejects runtime outputs outside the supported tensor types', async () => {
    const create = spyOn(ort.InferenceSession, 'create').mockResolvedValue(
      fakeRuntimeSession(['wide'], {
        wide: new ort.Tensor('float64', new Float64Array([1.5]), [1]),
      }),
    );
    try {
      const session = await Session.fromBytes(new Uint8Array());
      await expect(session.run({})).rejects.toThrow(
        'unsupported output tensor type: wide (float64)',
      );
    } finally {
      create.mockRestore();
    }
  });

  test('still creates sessions when the bundled wasm directory cannot be configured', async () => {
    // Make sure the regular module instance has configured the runtime first.
    await (await Session.fromPath(xorOnnx)).release();
    const configuredPaths = ort.env.wasm.wasmPaths;
    let attempts = 0;
    Object.defineProperty(ort.env.wasm, 'wasmPaths', {
      configurable: true,
      enumerable: true,
      get: () => configuredPaths,
      set: () => {
        attempts++;
        throw new Error('wasm paths are read-only in this bundle');
      },
    });
    try {
      // A fresh module instance runs the one-time wasm configuration again.
      const specifier = '../src/session.ts?unconfigured';
      const fresh = (await import(specifier)) as typeof import('../src/session.ts');
      const session = await fresh.Session.fromPath(xorOnnx);
      const out = await session.run({
        input: { data: new Float32Array([0, 1, 1, 1]), dims: [2, 2] },
      });
      await session.release();
      expect(attempts).toBe(1);
      expect([...(out.output?.data ?? [])].map((v) => (Number(v) > 0.5 ? 1 : 0))).toEqual([1, 0]);
    } finally {
      Object.defineProperty(ort.env.wasm, 'wasmPaths', {
        configurable: true,
        enumerable: true,
        writable: true,
        value: configuredPaths,
      });
    }
  });
});
