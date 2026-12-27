import { describe, expect, test } from 'bun:test';
import {
  assistantMessage,
  CHAT_MEMORY_CONVERSATION_ID,
  type ChatMessage,
  ContextCompressionAdvisor,
  ContextCompressionError,
  chatClientRequest,
  chatClientResponse,
  DEFAULT_CHAT_MEMORY_PRECEDENCE_ORDER,
  DEFAULT_CONTEXT_COMPRESSION_ORDER,
  HIGHEST_PRECEDENCE,
  MessageWindowChatMemory,
  media,
  Prompt,
  parseContextCompressionRequest,
  parseContextCompressionResult,
  systemMessage,
  toolCall,
  toolResponse,
  toolResponseMessage,
  userMessage,
} from '../src/index.ts';

const counter = { count: (messages: readonly unknown[]) => messages.length * 10 };

function conversation() {
  return [
    systemMessage('system'),
    userMessage('old user'),
    assistantMessage('old assistant'),
    assistantMessage(null, { toolCalls: [toolCall('1', 'lookup', {})] }),
    toolResponseMessage([toolResponse('1', 'lookup', 'result')]),
    userMessage('image', { media: [media('image/png', 'data')] }),
    userMessage('current'),
  ];
}

describe('ContextCompressionAdvisor', () => {
  test('runs after memory and before retrieval while preserving protected messages', async () => {
    const original = conversation();
    const diagnostics: unknown[] = [];
    const advisor = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: counter,
      compressor: {
        compress(request) {
          expect(request.protectedIndices).toEqual([0, 3, 4, 5, 6]);
          return {
            messages: request.protectedIndices.map(
              (index) => request.messages[index] as ChatMessage,
            ),
            compressedRanges: [{ start: 1, end: 3 }],
          };
        },
      },
      onCompression: (diagnostic) => diagnostics.push(diagnostic),
    });
    expect(DEFAULT_CONTEXT_COMPRESSION_ORDER).toBeGreaterThan(DEFAULT_CHAT_MEMORY_PRECEDENCE_ORDER);
    expect(DEFAULT_CONTEXT_COMPRESSION_ORDER).toBeLessThan(HIGHEST_PRECEDENCE + 250);
    const processed = await advisor.before(chatClientRequest(new Prompt(original)));
    expect(processed.prompt.messages.map((message) => message.text)).toEqual([
      'system',
      null,
      null,
      'image',
      'current',
    ]);
    expect(diagnostics).toMatchObject([
      {
        originalTokens: 70,
        finalTokens: 50,
        compressedRanges: [{ start: 1, end: 3 }],
        persistence: 'request',
      },
    ]);
  });

  test('rejects changed protected messages and still-over-budget output', async () => {
    const request = chatClientRequest(new Prompt(conversation()));
    const removing = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: counter,
      compressor: { compress: () => ({ messages: [], compressedRanges: [{ start: 1, end: 3 }] }) },
    });
    await expect(removing.before(request)).rejects.toMatchObject({
      code: 'PROTECTED_MESSAGE_REMOVED',
    });

    const overBudget = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: counter,
      compressor: {
        compress: () => ({ messages: conversation(), compressedRanges: [{ start: 1, end: 2 }] }),
      },
    });
    await expect(overBudget.before(request)).rejects.toMatchObject({ code: 'OVER_BUDGET' });
  });

  test('persists atomically only for replaceable memories', async () => {
    const plainMemory = {
      add() {},
      get() {
        return [];
      },
      clear() {},
    };
    expect(
      () =>
        new ContextCompressionAdvisor({
          tokenBudget: 10,
          tokenCounter: counter,
          compressor: { compress: () => ({ messages: [], compressedRanges: [] }) },
          persistence: 'memory',
          chatMemory: plainMemory,
        }),
    ).toThrow(ContextCompressionError);

    const memory = MessageWindowChatMemory.of({ maxMessages: 20 });
    memory.add('conversation', conversation());
    const advisor = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: counter,
      compressor: {
        compress: (request) => ({
          messages: request.protectedIndices.map((index) => request.messages[index] as ChatMessage),
          compressedRanges: [{ start: 1, end: 3 }],
        }),
      },
      persistence: 'memory',
      chatMemory: memory,
    });
    const request = chatClientRequest(new Prompt(conversation()), {
      [CHAT_MEMORY_CONVERSATION_ID]: 'conversation',
    });
    await advisor.before(request);
    expect(memory.get('conversation').map((message) => message.text)).toEqual([
      'system',
      null,
      null,
      'image',
      'current',
    ]);
  });

  test('applies on both call and stream paths and skips within-budget requests', async () => {
    let compressions = 0;
    const advisor = new ContextCompressionAdvisor({
      tokenBudget: 10,
      tokenCounter: { count: () => 1 },
      compressor: {
        compress: () => {
          compressions++;
          return { messages: [], compressedRanges: [] };
        },
      },
    });
    const request = chatClientRequest(new Prompt([userMessage('current')]));
    await advisor.adviseCall(request, {
      callAdvisors: [],
      nextCall: async (next) => chatClientResponse(undefined, next.context),
    });
    const streamed = [];
    for await (const response of advisor.adviseStream(request, {
      streamAdvisors: [],
      async *nextStream(next) {
        yield chatClientResponse(undefined, next.context);
      },
    }))
      streamed.push(response);
    expect(streamed).toHaveLength(1);
    expect(compressions).toBe(0);
  });
});

const keepProtected = {
  compress: (request: {
    messages: readonly ChatMessage[];
    protectedIndices: readonly number[];
  }) => ({
    messages: request.protectedIndices.map((index) => request.messages[index] as ChatMessage),
    compressedRanges: [{ start: 1, end: 3 }],
  }),
};

describe('parseContextCompressionRequest / parseContextCompressionResult', () => {
  test('request parser returns valid requests and rejects malformed ones', () => {
    const valid = {
      messages: [userMessage('a'), userMessage('b')],
      tokenBudget: 10,
      originalTokens: 20,
      protectedIndices: [1],
    };
    expect(parseContextCompressionRequest(valid)).toBe(valid);

    const invalid: unknown[] = [
      undefined,
      { ...valid, messages: 'nope' },
      { ...valid, tokenBudget: 0 },
      { ...valid, originalTokens: -1 },
      { ...valid, protectedIndices: undefined },
      { ...valid, protectedIndices: [2] },
      { ...valid, protectedIndices: [0.5] },
    ];
    for (const value of invalid) {
      let thrown: unknown;
      try {
        parseContextCompressionRequest(value);
      } catch (error) {
        thrown = error;
      }
      expect(thrown).toBeInstanceOf(ContextCompressionError);
      expect(thrown).toMatchObject({
        code: 'INVALID_REQUEST',
        message: 'Invalid context compression request',
      });
    }
  });

  test('result parser returns valid results and rejects malformed ones', () => {
    const valid = { messages: [userMessage('a')], compressedRanges: [{ start: 0, end: 2 }] };
    expect(parseContextCompressionResult(valid)).toBe(valid);

    const invalid: unknown[] = [
      null,
      { ...valid, messages: undefined },
      { ...valid, messages: ['not a message'] },
      { ...valid, messages: [{ messageType: 'robot', text: 'x', metadata: {} }] },
      { ...valid, messages: [{ messageType: 'user', text: 1, metadata: {} }] },
      { ...valid, messages: [{ messageType: 'user', text: 'x', metadata: null }] },
      { ...valid, compressedRanges: undefined },
      { ...valid, compressedRanges: [null] },
      { ...valid, compressedRanges: [{ start: -1, end: 2 }] },
      { ...valid, compressedRanges: [{ start: 0, end: 1.5 }] },
      { ...valid, compressedRanges: [{ start: 2, end: 2 }] },
    ];
    for (const value of invalid) {
      let thrown: unknown;
      try {
        parseContextCompressionResult(value);
      } catch (error) {
        thrown = error;
      }
      expect(thrown).toBeInstanceOf(ContextCompressionError);
      expect(thrown).toMatchObject({
        code: 'INVALID_RESULT',
        message: 'Invalid context compressor result',
      });
    }
  });
});

describe('ContextCompressionAdvisor validation', () => {
  test('constructor rejects a non-positive or fractional tokenBudget', () => {
    for (const tokenBudget of [0, -5, 1.5, Number.NaN]) {
      expect(
        () =>
          new ContextCompressionAdvisor({
            tokenBudget,
            tokenCounter: counter,
            compressor: keepProtected,
          }),
      ).toThrow('tokenBudget must be a positive integer');
    }
  });

  test('constructor requires both a tokenCounter and a compressor', () => {
    expect(
      () =>
        new ContextCompressionAdvisor({
          tokenBudget: 10,
          tokenCounter: undefined as never,
          compressor: keepProtected,
        }),
    ).toThrow('Both tokenCounter and compressor must be supplied');
    expect(
      () =>
        new ContextCompressionAdvisor({
          tokenBudget: 10,
          tokenCounter: counter,
          compressor: undefined as never,
        }),
    ).toThrow('Both tokenCounter and compressor must be supplied');
  });

  test('wraps unexpected compressor failures and keeps the original error as cause', async () => {
    const boom = new Error('summarizer offline');
    const advisor = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: counter,
      compressor: {
        compress: () => {
          throw boom;
        },
      },
    });
    const error = await advisor
      .before(chatClientRequest(new Prompt(conversation())))
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ContextCompressionError);
    expect(error).toMatchObject({
      code: 'INVALID_RESULT',
      message: 'Context compressor failed',
      cause: boom,
    });
  });

  test('surfaces a malformed compressor result as INVALID_RESULT without re-wrapping it', async () => {
    const advisor = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: counter,
      compressor: { compress: () => ({ messages: 'nope' }) as never },
    });
    const error = await advisor
      .before(chatClientRequest(new Prompt(conversation())))
      .catch((e: unknown) => e);
    expect(error).toMatchObject({
      code: 'INVALID_RESULT',
      message: 'Invalid context compressor result',
    });
    expect((error as Error).cause).toBeUndefined();
  });

  test('rejects compressed ranges that overlap, exceed the input, or cover protected messages', async () => {
    const request = chatClientRequest(new Prompt(conversation()));
    const badRanges = [
      // overlapping / out of order
      [
        { start: 1, end: 3 },
        { start: 2, end: 3 },
      ],
      // beyond the 7 input messages
      [{ start: 1, end: 8 }],
      // index 0 is the protected system message
      [{ start: 0, end: 2 }],
    ];
    for (const compressedRanges of badRanges) {
      const advisor = new ContextCompressionAdvisor({
        tokenBudget: 50,
        tokenCounter: counter,
        compressor: {
          compress: (r) => ({ ...keepProtected.compress(r), compressedRanges }),
        },
      });
      await expect(advisor.before(request)).rejects.toMatchObject({
        code: 'INVALID_RESULT',
        message: 'Compressed ranges overlap, exceed the input, or include protected messages',
      });
    }
  });

  test('rejects invalid token counts for both the original and the compressed context', async () => {
    const request = chatClientRequest(new Prompt(conversation()));
    const badOriginal = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: { count: () => -1 },
      compressor: keepProtected,
    });
    await expect(badOriginal.before(request)).rejects.toMatchObject({
      code: 'INVALID_RESULT',
      message: 'TokenCounter returned an invalid original token count',
    });

    let counts = 0;
    const badFinal = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: { count: () => (counts++ === 0 ? 70 : Number.NaN) },
      compressor: keepProtected,
    });
    await expect(badFinal.before(request)).rejects.toMatchObject({
      code: 'INVALID_RESULT',
      message: 'TokenCounter returned an invalid final token count',
    });
  });

  test('memory persistence requires a conversation id and leaves memory untouched without one', async () => {
    const memory = MessageWindowChatMemory.of({ maxMessages: 20 });
    memory.add('conversation', conversation());
    const diagnostics: unknown[] = [];
    const advisor = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: counter,
      compressor: keepProtected,
      persistence: 'memory',
      chatMemory: memory,
      onCompression: (d) => diagnostics.push(d),
    });
    await expect(
      advisor.before(chatClientRequest(new Prompt(conversation()))),
    ).rejects.toMatchObject({
      code: 'INVALID_REQUEST',
      message: `Persistent compression requires context key '${CHAT_MEMORY_CONVERSATION_ID}'`,
    });
    expect(memory.get('conversation')).toHaveLength(7);
    expect(diagnostics).toEqual([]);
  });

  test('rejects a compressor that truncates the input message list in place', async () => {
    const messages = conversation();
    const advisor = new ContextCompressionAdvisor({
      tokenBudget: 50,
      tokenCounter: counter,
      compressor: {
        compress: (request) => {
          (request.messages as ChatMessage[]).length = 0;
          return { messages: [], compressedRanges: [] };
        },
      },
    });
    await expect(advisor.before(chatClientRequest(new Prompt(messages)))).rejects.toMatchObject({
      code: 'INVALID_RESULT',
      message: 'Protected message index is invalid',
    });
  });
});
