import { describe, expect, test } from 'bun:test';
import {
  assistantMessage,
  systemMessage,
  toolCall,
  toolResponseMessage,
  userMessage,
} from '../src/chat/messages/factories.ts';
import { Prompt } from '../src/chat/prompt/prompt.ts';
import { media } from '../src/content/media.ts';
import { textDocument } from '../src/document/document.ts';
import { AiError } from '../src/model/errors.ts';
import {
  WorkersAiChatModel,
  WorkersAiEmbeddingModel,
  workersAiChatModel,
  workersAiEmbeddingModel,
} from '../src/provider/workers-ai/index.ts';
import { functionToolCallback } from '../src/tool/function-tool-callback.ts';

const modelId = '@cf/meta/llama-3.1-8b-instruct';

describe('WorkersAiChatModel', () => {
  test('calls the binding and maps a Workers AI response', async () => {
    let seenModel = '';
    let seenInputs: Record<string, unknown> = {};
    const binding = {
      async run(model: string, inputs: Record<string, unknown>, options?: { gateway?: unknown }) {
        seenModel = model;
        seenInputs = inputs;
        expect(options?.gateway).toEqual({ id: 'gw' });
        return {
          response: 'Yorktown',
          usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
        };
      },
    };
    const model = WorkersAiChatModel.of(
      { binding },
      {
        model: modelId,
        temperature: 0.2,
        gateway: { id: 'gw' },
      },
    );
    const response = await model.call(
      new Prompt(
        [
          systemMessage('Be brief.'),
          userMessage('Where?'),
          assistantMessage('', { toolCalls: [toolCall('c1', 'lookup', { q: 'town' })] }),
          toolResponseMessage([{ id: 'c1', name: 'lookup', responseData: '{"city":"Yorktown"}' }]),
        ],
        {
          toolCallbacks: [
            functionToolCallback({
              name: 'lookup',
              description: 'Look up a place',
              inputSchema: { type: 'object', properties: { q: { type: 'string' } } },
              call: () => 'ok',
            }),
          ],
          maxTokens: 32,
        },
      ),
    );
    expect(seenModel).toBe(modelId);
    expect(seenInputs.temperature).toBe(0.2);
    expect(seenInputs.max_tokens).toBe(32);
    const messages = seenInputs.messages as Array<Record<string, unknown>>;
    expect(messages[2]?.tool_calls).toEqual([{ name: 'lookup', arguments: { q: 'town' } }]);
    expect(messages[3]).toMatchObject({ role: 'tool', name: 'lookup' });
    expect(response.content).toBe('Yorktown');
    expect(response.metadata.usage?.totalTokens).toBe(4);
  });

  test('maps tool calls and an OpenAI-shaped payload', async () => {
    const model = new WorkersAiChatModel({
      binding: asyncBinding({
        choices: [
          {
            message: {
              content: null,
              tool_calls: [{ id: 'call_1', function: { name: 'ping', arguments: '{"ok":true}' } }],
            },
            finish_reason: 'tool_calls',
          },
        ],
      }),
    });
    const response = await model.call(new Prompt('hi'));
    expect(response.hasToolCalls()).toBe(true);
    expect(response.getResult()?.output.toolCalls[0]).toMatchObject({
      id: 'call_1',
      name: 'ping',
      arguments: '{"ok":true}',
    });
  });

  test('resolves a getter after the Worker env is published', async () => {
    let env: {
      AI?: { run: (model: string, inputs: Record<string, unknown>) => Promise<unknown> };
    } = {};
    const model = new WorkersAiChatModel({
      binding: () => env.AI,
      model: modelId,
    });
    await expect(model.call(new Prompt('hi'))).rejects.toMatchObject({ code: 'invalid-request' });
    env = { AI: asyncBinding({ response: 'ready' }) };
    expect((await model.call(new Prompt('hi'))).content).toBe('ready');
  });

  test('rejects an empty prompt, media, and provider failures', async () => {
    const model = new WorkersAiChatModel({
      binding: {
        run: async () => {
          throw new Error('upstream down');
        },
      },
    });
    await expect(model.call(new Prompt([]))).rejects.toMatchObject({ code: 'invalid-request' });
    await expect(
      model.call(new Prompt([userMessage('see', { media: [media('image/png', 'aGVsbG8=')] })])),
    ).rejects.toMatchObject({ code: 'invalid-request' });
    await expect(model.call(new Prompt('hi'))).rejects.toMatchObject({
      code: 'provider-error',
      message: 'upstream down',
    });
  });

  test('stops when the request is already cancelled', async () => {
    const controller = new AbortController();
    controller.abort();
    const model = new WorkersAiChatModel({ binding: asyncBinding({ response: 'nope' }) });
    await expect(model.call(new Prompt('hi', { signal: controller.signal }))).rejects.toMatchObject(
      {
        code: 'cancelled',
      },
    );
  });

  test('streams SSE token deltas and a terminal tool call', async () => {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('data: {"response":"Hello"}\n\n'));
        controller.enqueue(encoder.encode('data: {"response":" world"}\n'));
        controller.enqueue(
          encoder.encode(
            'data: {"response":"","tool_calls":[{"name":"ping","arguments":{"ok":true}}]}\n',
          ),
        );
        controller.enqueue(encoder.encode('data: [DONE]\n'));
        controller.close();
      },
    });
    const model = new WorkersAiChatModel({ binding: asyncBinding(stream) });
    const chunks = [];
    for await (const chunk of model.stream(new Prompt('hi')) ?? []) {
      chunks.push(chunk);
    }
    expect(chunks.at(-1)?.content).toBe('Hello world');
    expect(chunks.at(-1)?.hasToolCalls()).toBe(true);
  });

  test('streams an async iterable and constructs a model from the factory', async () => {
    async function* events() {
      yield { response: 'one' };
      yield 'data: {"response":"two"}\n';
    }
    const model = workersAiChatModel({ binding: asyncBinding(events()) });
    const chunks = [];
    for await (const chunk of model.stream(new Prompt('hi')) ?? []) {
      chunks.push(chunk.content);
    }
    expect(chunks).toEqual(['one', 'onetwo']);
  });

  test('appends token deltas and replaces a full message snapshot', async () => {
    async function* events() {
      yield { response: 'ha' };
      yield { response: 'ha' };
      yield { choices: [{ delta: { content: ' ' } }] };
      yield { choices: [{ delta: { content: 'The' } }] };
      yield { choices: [{ message: { content: 'done' } }] };
    }
    const model = new WorkersAiChatModel({ binding: asyncBinding(events()) });
    const chunks = [];
    for await (const chunk of model.stream(new Prompt('hi')) ?? []) {
      chunks.push(chunk.content);
    }
    expect(chunks).toEqual(['ha', 'haha', 'haha ', 'haha The', 'done']);
  });
});

describe('WorkersAiEmbeddingModel', () => {
  test('embeds a batch from data rows and a wrapped flat vector', async () => {
    const rows = new WorkersAiEmbeddingModel({
      binding: asyncBinding({
        data: [
          [0.1, 0.2],
          [0.3, 0.4],
        ],
      }),
    });
    expect(await rows.embedBatch(['a', 'b'])).toEqual([
      [0.1, 0.2],
      [0.3, 0.4],
    ]);

    const flat = WorkersAiEmbeddingModel.of({
      binding: asyncBinding({ result: { shape: [1, 2], data: [0.5, 0.6] } }),
    });
    const doc = textDocument('hello', {}, 'd1');
    expect(await flat.embedDocument(doc)).toEqual([0.5, 0.6]);

    const factory = workersAiEmbeddingModel({
      binding: asyncBinding({ data: [[1, 2]] }),
    });
    expect(await factory.embed('x')).toEqual([1, 2]);
  });

  test('reports a provider error when the payload has no vectors', async () => {
    const model = new WorkersAiEmbeddingModel({ binding: asyncBinding({ data: 'nope' }) });
    await expect(model.embed('hi')).rejects.toMatchObject({ code: 'provider-error' });
    expect(await new WorkersAiEmbeddingModel({ binding: asyncBinding({}) }).embedBatch([])).toEqual(
      [],
    );
  });
});

describe('WorkersAiChatModel request and response edge cases', () => {
  test('a binding failure after the signal aborts is reported as cancelled, not a provider error', async () => {
    const controller = new AbortController();
    const model = new WorkersAiChatModel({
      model: modelId,
      binding: {
        run: async () => {
          controller.abort();
          throw new Error('socket closed');
        },
      },
    });
    await expect(model.call(new Prompt('hi', { signal: controller.signal }))).rejects.toMatchObject(
      {
        code: 'cancelled',
        details: { provider: 'workers-ai', model: modelId },
      },
    );
  });

  test('call uses a top-level finish_reason and infers tool_calls when none is given', async () => {
    const explicit = await new WorkersAiChatModel({
      binding: asyncBinding({ response: 'cut', finish_reason: 'length' }),
    }).call(new Prompt('hi'));
    expect(explicit.getResult()?.metadata.finishReason).toBe('length');

    const inferred = await new WorkersAiChatModel({
      binding: asyncBinding({ tool_calls: [{ name: 'lookup', arguments: { q: 'town' } }] }),
    }).call(new Prompt('hi'));
    expect(inferred.getResult()?.metadata.finishReason).toBe('tool_calls');
    expect(inferred.getResult()?.output.toolCalls.map((call) => call.name)).toEqual(['lookup']);
  });

  test('stream surfaces finish reasons from the event and from the first choice', async () => {
    async function* events() {
      yield { response: 'a' };
      yield { response: 'b', finish_reason: 'length' };
      yield { choices: [{ delta: { content: 'c' }, finish_reason: 'stop' }] };
    }
    const model = new WorkersAiChatModel({ binding: asyncBinding(events()) });
    const reasons: (string | undefined)[] = [];
    for await (const chunk of model.stream(new Prompt('hi'))) {
      reasons.push(chunk.getResult()?.metadata.finishReason);
    }
    expect(reasons).toEqual([undefined, 'length', 'stop']);
  });

  test('stream stops with a cancellation when the signal aborts between async-iterable items', async () => {
    const controller = new AbortController();
    async function* events() {
      controller.abort();
      yield { response: 'never delivered' };
    }
    const model = new WorkersAiChatModel({ binding: asyncBinding(events()) });
    const seen: string[] = [];
    const consume = async () => {
      for await (const chunk of model.stream(new Prompt('hi', { signal: controller.signal }))) {
        seen.push(chunk.content);
      }
    };
    await expect(consume()).rejects.toMatchObject({
      code: 'cancelled',
      details: { provider: 'workers-ai' },
    });
    expect(seen).toEqual([]);
  });

  test('stream cancels a ReadableStream body when the signal aborts before the first read', async () => {
    const controller = new AbortController();
    let cancelled = false;
    const body = new ReadableStream<Uint8Array>({
      start(streamController) {
        streamController.enqueue(new TextEncoder().encode('data: {"response":"late"}\n'));
      },
      cancel() {
        cancelled = true;
      },
    });
    const model = new WorkersAiChatModel({
      binding: {
        run: async () => {
          controller.abort();
          return body;
        },
      },
    });
    const seen: string[] = [];
    const consume = async () => {
      for await (const chunk of model.stream(new Prompt('hi', { signal: controller.signal }))) {
        seen.push(chunk.content);
      }
    };
    await expect(consume()).rejects.toMatchObject({ code: 'cancelled' });
    expect(seen).toEqual([]);
    expect(cancelled).toBe(true);
  });

  test('stream yields a single chunk when the binding returns a plain response object', async () => {
    const model = new WorkersAiChatModel({ binding: asyncBinding({ response: 'whole answer' }) });
    const chunks: string[] = [];
    for await (const chunk of model.stream(new Prompt('hi'))) chunks.push(chunk.content);
    expect(chunks).toEqual(['whole answer']);
  });

  test('stream treats a non-JSON data line as literal response text', async () => {
    async function* events() {
      yield 'data: plain words\n';
      yield 'data: [DONE]\n';
    }
    const model = new WorkersAiChatModel({ binding: asyncBinding(events()) });
    const chunks: string[] = [];
    for await (const chunk of model.stream(new Prompt('hi'))) chunks.push(chunk.content);
    expect(chunks).toEqual(['plain words']);
  });

  test('stream ignores body chunks that are neither text nor bytes', async () => {
    const body = new ReadableStream<unknown>({
      start(streamController) {
        streamController.enqueue(42);
        streamController.enqueue('data: {"response":"ok"}\n');
        streamController.close();
      },
    });
    const model = new WorkersAiChatModel({ binding: asyncBinding(body) });
    const chunks: string[] = [];
    for await (const chunk of model.stream(new Prompt('hi'))) chunks.push(chunk.content);
    expect(chunks).toEqual(['ok']);
  });

  test('malformed JSON in the output schema and tool-call arguments is not sent as structured data', async () => {
    let seenInputs: Record<string, unknown> = {};
    const model = new WorkersAiChatModel({
      binding: {
        run: async (_model: string, inputs: Record<string, unknown>) => {
          seenInputs = inputs;
          return { response: 'ok' };
        },
      },
    });
    await model.call(
      new Prompt(
        [
          userMessage('Where?'),
          assistantMessage('', { toolCalls: [toolCall('c1', 'lookup', '{broken')] }),
        ],
        { outputSchema: '{broken' },
      ),
    );
    expect(seenInputs).not.toHaveProperty('response_format');
    expect(seenInputs.messages).toEqual([
      { role: 'user', content: 'Where?' },
      { role: 'assistant', content: '', tool_calls: [{ name: 'lookup', arguments: '{broken' }] },
    ]);
  });

  test('providerOptions supply the gateway and only string-valued extra headers', async () => {
    const seen: unknown[] = [];
    const binding = {
      run: async (_model: string, _inputs: Record<string, unknown>, options?: unknown) => {
        seen.push(options);
        return { response: 'ok' };
      },
    };
    const model = new WorkersAiChatModel({ binding });
    await model.call(
      new Prompt('hi', {
        providerOptions: { gateway: { id: 'gw' }, extraHeaders: { 'x-trace': 't1', retries: 3 } },
      }),
    );
    await model.call(new Prompt('hi', { providerOptions: { extraHeaders: { retries: 3 } } }));
    await model.call(new Prompt('hi', { providerOptions: { extraHeaders: 'x-trace: t1' } }));
    expect(seen).toEqual([
      { gateway: { id: 'gw' }, extraHeaders: { 'x-trace': 't1' } },
      undefined,
      undefined,
    ]);
  });
});

describe('WorkersAiEmbeddingModel failures and flat vectors', () => {
  test('rethrows AiError from the binding unchanged and wraps other failures as provider errors', async () => {
    const original = new AiError('quota exhausted', 'rate-limit', { provider: 'workers-ai' });
    const failing = (error: unknown) =>
      new WorkersAiEmbeddingModel({
        model: 'embed-model',
        binding: {
          run: async () => {
            throw error;
          },
        },
      });
    await expect(failing(original).embed('hi')).rejects.toBe(original);
    await expect(failing(new Error('binding offline')).embed('hi')).rejects.toMatchObject({
      code: 'provider-error',
      message: 'binding offline',
      details: { provider: 'workers-ai', model: 'embed-model' },
    });
    await expect(failing('not an error').embed('hi')).rejects.toMatchObject({
      code: 'provider-error',
      message: 'Workers AI embedding failed',
    });
  });

  test('a flat vector without a shape is one embedding only for a single input', async () => {
    const model = new WorkersAiEmbeddingModel({ binding: asyncBinding({ data: [0.1, 0.2, 0.3] }) });
    expect(await model.embedBatch(['only'])).toEqual([[0.1, 0.2, 0.3]]);
    await expect(model.embedBatch(['a', 'b'])).rejects.toMatchObject({
      code: 'provider-error',
      message: 'Workers AI returned no embeddings',
    });
  });
});

function asyncBinding(payload: unknown) {
  return {
    run: async () => payload,
  };
}
