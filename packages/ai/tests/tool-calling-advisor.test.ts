import { describe, expect, test } from 'bun:test';
import {
  type CallAdvisorChain,
  ChatClient,
  type ChatClientRequest,
  type ChatClientResponse,
  ChatResponse,
  chatClientRequest,
  chatClientResponse,
  FakeChatModel,
  functionToolCallback,
  HIGHEST_PRECEDENCE,
  LOWEST_PRECEDENCE,
  Prompt,
  type StreamAdvisorChain,
  ToolCallingAdvisor,
  toolCall,
  toolCallResponse,
} from '../src/index.ts';

describe('ToolCallingAdvisor order bounds', () => {
  test('rejects orders at or beyond the precedence limits and accepts values strictly inside', () => {
    for (const order of [HIGHEST_PRECEDENCE, LOWEST_PRECEDENCE]) {
      expect(() => new ToolCallingAdvisor({ order })).toThrow(
        'advisorOrder must be between HIGHEST_PRECEDENCE and LOWEST_PRECEDENCE',
      );
      expect(() => ToolCallingAdvisor.builder().advisorOrder(order).build()).toThrow(
        /advisorOrder must be between/,
      );
    }
    expect(new ToolCallingAdvisor({ order: HIGHEST_PRECEDENCE + 1 }).order).toBe(
      HIGHEST_PRECEDENCE + 1,
    );
  });
});

describe('ToolCallingAdvisor streaming', () => {
  test('a returnDirect tool short-circuits the stream with the tool result', async () => {
    let invocations = 0;
    const direct = functionToolCallback({
      name: 'lookup',
      returnDirect: true,
      call: () => {
        invocations += 1;
        return 'direct-result';
      },
    });
    const model = new FakeChatModel(() => toolCallResponse([toolCall('1', 'lookup', {})]));

    const chunks: string[] = [];
    for await (const part of ChatClient.create(model)
      .prompt()
      .user('q')
      .tools(direct)
      .stream()
      .content()) {
      chunks.push(part);
    }

    expect(chunks).toEqual(['direct-result']);
    expect(invocations).toBe(1);
    // The model is not asked again after the direct tool result.
    expect(model.calls).toHaveLength(1);
  });
});

describe('ToolCallingAdvisor with chains that do not support copy()', () => {
  function setup() {
    const invocations: unknown[] = [];
    const echo = functionToolCallback({
      name: 'echo',
      call: (input: unknown) => {
        invocations.push(input);
        return 'echoed';
      },
    });
    const request = chatClientRequest(new Prompt('q', { toolCallbacks: [echo] }));
    const seen: ChatClientRequest[] = [];
    const respond = (next: ChatClientRequest): ChatClientResponse => {
      seen.push(next);
      return chatClientResponse(
        seen.length === 1
          ? toolCallResponse([toolCall('1', 'echo', { v: 1 })])
          : ChatResponse.of('final answer'),
        next.context,
      );
    };
    return { invocations, request, seen, respond };
  }

  test('adviseCall re-enters the same chain via nextCall() for each tool round', async () => {
    const { invocations, request, seen, respond } = setup();
    const chain: CallAdvisorChain = {
      callAdvisors: [],
      nextCall: async (next) => respond(next),
    };

    const response = await new ToolCallingAdvisor().adviseCall(request, chain);

    expect(response.chatResponse?.content).toBe('final answer');
    expect(invocations).toEqual([{ v: 1 }]);
    expect(seen).toHaveLength(2);
    expect(seen[1]?.prompt.messages.map((m) => m.messageType)).toEqual([
      'user',
      'assistant',
      'tool',
    ]);
  });

  test('adviseStream re-enters the same chain via nextStream() and hides the tool-call round', async () => {
    const { invocations, request, seen, respond } = setup();
    const chain: StreamAdvisorChain = {
      streamAdvisors: [],
      async *nextStream(next) {
        yield respond(next);
      },
    };

    const contents: Array<string | null | undefined> = [];
    for await (const chunk of new ToolCallingAdvisor().adviseStream(request, chain)) {
      contents.push(chunk.chatResponse?.content);
    }

    expect(contents).toEqual(['final answer']);
    expect(invocations).toEqual([{ v: 1 }]);
    expect(seen).toHaveLength(2);
  });
});
