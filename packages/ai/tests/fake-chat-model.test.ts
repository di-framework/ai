import { describe, expect, test } from 'bun:test';
import type { ChatResponse } from '../src/chat/model/chat-response.ts';
import { Prompt } from '../src/chat/prompt/prompt.ts';
import {
  FakeChatModel,
  requestContains,
  ScriptedChatModel,
  toolCallResponse,
} from '../src/testing/fake-chat-model.ts';

describe('FakeChatModel.stream', () => {
  test('yields a content-less response once, unchanged', async () => {
    const toolOnly = toolCallResponse([
      { id: 'c1', type: 'function', name: 'lookup', arguments: '{}' },
    ]);
    const model = new FakeChatModel(() => toolOnly);

    const chunks: ChatResponse[] = [];
    for await (const chunk of model.stream(new Prompt('go'))) chunks.push(chunk);

    expect(chunks).toHaveLength(1);
    expect(chunks[0]).toBe(toolOnly);
    expect(model.calls).toHaveLength(1);
  });
});

describe('ScriptedChatModel', () => {
  test('skips turns whose predicate does not match and never revisits them', async () => {
    const model = new ScriptedChatModel([
      { when: requestContains('weather'), respond: 'sunny' },
      { when: requestContains('time'), respond: 'noon' },
      { respond: 'fallback' },
    ]);

    // The first turn does not match and is consumed; the second one answers.
    expect((await model.call(new Prompt('what time is it?'))).content).toBe('noon');
    // The skipped "weather" turn is gone, so the unconditional turn answers.
    expect((await model.call(new Prompt('weather please'))).content).toBe('fallback');
    await expect(model.call(new Prompt('anything'))).rejects.toThrow(
      'ScriptedChatModel has no remaining turns',
    );
    expect(model.calls).toHaveLength(3);
  });
});
