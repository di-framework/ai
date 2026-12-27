import { describe, expect, test } from 'bun:test';
import {
  mkdtempSync,
  readdirSync,
  readFileSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  type CallAdvisorChain,
  type ChatModel,
  ChatResponse,
  chatClientRequest,
  chatClientResponse,
  Prompt,
  ScriptedChatModel,
  type StreamAdvisorChain,
  toolCall,
  toolCallResponse,
} from '@di-framework/ai';
import {
  agentSkill,
  assertSkillsIndexCurrent,
  buildSkillsIndex,
  cosineSimilarity,
  LocalSkillIndexWriter,
  LocalSkillVectorSearch,
  loadSkillsIndex,
  rankSkillsIndex,
  type SkillEmbedder,
  SkillsAgent,
  SkillsIndex,
  SkillsRetrievalAdvisor,
  type SkillTokenChunkOptions,
  scoreSkillsIndexEntry,
  searchSkillsIndex,
  skillsTool,
} from '../src/index.ts';

class TestEmbedder implements SkillEmbedder {
  readonly id = 'test-embedding-model@test-revision';
  readonly model = 'test-embedding-model';
  readonly revision = 'test-revision';
  calls = 0;
  readonly splitTexts: string[] = [];

  async embed(texts: readonly string[]): Promise<readonly Float32Array[]> {
    this.calls++;
    return texts.map((text) => {
      const lower = text.toLowerCase();
      if (lower.includes('pdf')) return new Float32Array([1, 0, 0]);
      if (lower.includes('postgres')) return new Float32Array([0, 1, 0]);
      return new Float32Array([0, 0, 1]);
    });
  }

  async split(text: string, options: SkillTokenChunkOptions): Promise<readonly string[]> {
    this.splitTexts.push(text);
    return [`${options.prefix ?? ''}${text}`];
  }
}

function testSkills() {
  return [
    agentSkill({
      name: 'pdf-reader',
      description: 'Read and extract tables from PDF documents.',
      content: 'Use the PDF parser.',
    }),
    agentSkill({
      name: 'postgres-reviewer',
      description: 'Review PostgreSQL schemas and queries.',
      content: 'Inspect indexes and row-level security.',
    }),
    agentSkill({
      name: 'weather-reporter',
      description: 'Report weather forecasts for a city.',
      content: 'Use the weather service.',
    }),
  ];
}

async function indexedFixture() {
  const directory = mkdtempSync(join(tmpdir(), 'skills-index-'));
  const outputFile = join(directory, 'skills.jsonl');
  const embedder = new TestEmbedder();
  const skills = testSkills();
  const result = await buildSkillsIndex({
    skills,
    outputFile,
    threshold: 2,
    retrievalLimit: 2,
    batchSize: 2,
    embedder,
  });
  return { directory, outputFile, embedder, skills, result, index: loadSkillsIndex(outputFile) };
}

describe('buildSkillsIndex', () => {
  test('SkillsIndex.builder exposes the complete build-time configuration', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-builder-'));
    const outputFile = join(directory, 'skills.jsonl');
    const embedder = new TestEmbedder();
    const progress: Array<[number, number]> = [];
    const [firstSkill, ...remainingSkills] = testSkills();
    if (!firstSkill) throw new Error('missing test skill');

    const builder = SkillsIndex.builder()
      .addSkill(firstSkill)
      .addSkills(remainingSkills.slice(0, 1))
      .addSkills(remainingSkills.slice(1))
      .addSkillsDirectories([])
      .addSkillsFiles([])
      .outputFile(outputFile)
      .threshold(2)
      .retrievalLimit(2)
      .batchSize(2)
      .chunkTokens(128)
      .chunkOverlapTokens(16)
      .embedder(embedder)
      .force()
      .onProgress((completed, total) => progress.push([completed, total]));

    expect(builder.toOptions()).toMatchObject({
      outputFile,
      threshold: 2,
      retrievalLimit: 2,
      batchSize: 2,
      chunkTokens: 128,
      chunkOverlapTokens: 16,
      force: true,
    });
    expect(
      SkillsIndex.builder().addSkillsDirectory('directory').addSkillsFile('skill.md').toOptions(),
    ).toMatchObject({ directories: ['directory'], files: ['skill.md'] });
    expect(await builder.build()).toMatchObject({ indexed: true, skillCount: 3, chunkCount: 3 });
    expect(progress).toEqual([
      [2, 3],
      [3, 3],
    ]);
  });

  test('skips embeddings at or below the catalog threshold', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-small-'));
    const outputFile = join(directory, 'skills.jsonl');
    const embedder = new TestEmbedder();
    const result = await buildSkillsIndex({
      skills: testSkills().slice(0, 2),
      outputFile,
      threshold: 2,
      embedder,
    });

    expect(result.indexed).toBe(false);
    expect(embedder.calls).toBe(0);
    const index = loadSkillsIndex(outputFile);
    expect(index.metadata.indexed).toBe(false);
    expect(index.entries).toEqual([]);
    expect(readFileSync(outputFile, 'utf8').trim().split('\n')).toHaveLength(1);
  });

  test('writes deterministic metadata and normalized vector records in batches', async () => {
    const fixture = await indexedFixture();
    expect(fixture.result).toMatchObject({
      indexed: true,
      skillCount: 3,
      chunkCount: 3,
      dimensions: 3,
    });
    expect(fixture.embedder.calls).toBe(2);
    expect(fixture.embedder.splitTexts[0]).toContain('name: "pdf-reader"');
    expect(fixture.embedder.splitTexts[0]).toContain('Use the PDF parser.');
    expect(fixture.index.metadata).toMatchObject({
      model: fixture.embedder.model,
      revision: fixture.embedder.revision,
      retrievalLimit: 2,
    });
    expect(fixture.index.entries.map((entry) => entry.name)).toEqual([
      'pdf-reader',
      'postgres-reviewer',
      'weather-reporter',
    ]);
    expect(fixture.index.entries[0]?.chunks).toHaveLength(1);
    expect(fixture.index.entries[0]?.chunks[0]?.embedding).toMatchObject({
      values: new Int8Array([127, 0, 0]),
    });
    expect(readFileSync(fixture.outputFile, 'utf8')).toContain('int8-per-vector-v1');
    expect(statSync(`${fixture.outputFile}.vectors.bin`).size).toBe(9);

    const secondEmbedder = new TestEmbedder();
    const unchanged = await buildSkillsIndex({
      skills: fixture.skills,
      outputFile: fixture.outputFile,
      threshold: 2,
      retrievalLimit: 2,
      embedder: secondEmbedder,
    });
    expect(unchanged.unchanged).toBe(true);
    expect(secondEmbedder.calls).toBe(0);
  });

  test('detects stale metadata while optionally allowing unindexed extra skills', async () => {
    const fixture = await indexedFixture();
    expect(() => assertSkillsIndexCurrent(fixture.index, fixture.skills)).not.toThrow();
    expect(() =>
      assertSkillsIndexCurrent(fixture.index, [
        ...fixture.skills,
        agentSkill({ name: 'extra', description: 'An extra skill.', content: 'extra' }),
      ]),
    ).toThrow(/stale/);
    expect(() =>
      assertSkillsIndexCurrent(
        fixture.index,
        [
          ...fixture.skills,
          agentSkill({ name: 'extra', description: 'An extra skill.', content: 'extra' }),
        ],
        { allowExtraSkills: true },
      ),
    ).not.toThrow();
    expect(() =>
      assertSkillsIndexCurrent(fixture.index, [
        ...fixture.skills.slice(0, 1),
        agentSkill({
          name: 'postgres-reviewer',
          description: 'Changed description.',
          content: 'changed',
        }),
        ...fixture.skills.slice(2),
      ]),
    ).toThrow(/description changed/);
  });
});

describe('skill index retrieval', () => {
  test('uses cosine similarity, top-k, and model identity', async () => {
    const fixture = await indexedFixture();
    expect(cosineSimilarity([1, 0], [0.5, 0.5])).toBeCloseTo(Math.SQRT1_2);
    expect(rankSkillsIndex(fixture.index, [0, 1, 0], { limit: 1 })[0]?.name).toBe(
      'postgres-reviewer',
    );
    const firstEntry = fixture.index.entries[0];
    if (!firstEntry) throw new Error('missing fixture entry');
    expect(scoreSkillsIndexEntry(firstEntry, [1, 0, 0])).toMatchObject({
      score: 1,
      matchedChunk: 0,
      matchedSource: 'document',
    });
    expect(
      scoreSkillsIndexEntry(
        {
          kind: 'skill',
          name: 'chunked',
          description: 'routing frontmatter',
          documentHash: 'test',
          chunks: [
            { source: 'document', embedding: new Float32Array([0, 1]) },
            { source: 'document', embedding: new Float32Array([1, 0]) },
          ],
        },
        [1, 0],
      ),
    ).toMatchObject({ score: 0.25, matchedChunk: 1 });
    expect(
      (
        await searchSkillsIndex(fixture.index, 'extract a PDF table', {
          embedder: fixture.embedder,
          limit: 1,
        })
      )[0]?.name,
    ).toBe('pdf-reader');

    const mismatched: SkillEmbedder = {
      id: 'other@other',
      model: 'other',
      revision: 'other',
      embed: async () => [new Float32Array([1, 0, 0])],
      split: async (text) => [text],
    };
    await expect(searchSkillsIndex(fixture.index, 'pdf', { embedder: mismatched })).rejects.toThrow(
      /query embedder/,
    );
  });

  test('rejects malformed and inconsistent JSONL', () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-bad-'));
    const file = join(directory, 'bad.jsonl');
    writeFileSync(file, '{}\n');
    expect(() => loadSkillsIndex(file)).toThrow(/Unsupported/);
  });

  test('continues to read version-2 JSONL indexes', () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-v2-'));
    const file = join(directory, 'legacy.jsonl');
    const vector = Buffer.alloc(8);
    vector.writeFloatLE(1, 0);
    vector.writeFloatLE(0, 4);
    const metadata = {
      kind: '@di-framework/ai-utils/skills-index',
      version: 2,
      indexed: true,
      skillCount: 1,
      chunkCount: 1,
      threshold: 0,
      retrievalLimit: 1,
      chunkTokens: 256,
      chunkOverlapTokens: 32,
      scoring: 'frontmatter-guided-document-cosine-v1',
      vectorEncoding: 'float32-le-base64',
      catalogHash: 'legacy',
      model: 'fixture',
      revision: '1',
      embedderId: 'fixture@1',
      dimensions: 2,
    };
    const entry = {
      kind: 'skill',
      name: 'legacy',
      description: 'legacy index',
      documentHash: 'hash',
      chunks: [{ source: 'document', vector: vector.toString('base64') }],
    };
    writeFileSync(file, `${JSON.stringify(metadata)}\n${JSON.stringify(entry)}\n`);
    expect(loadSkillsIndex(file).metadata.version).toBe(2);
    expect(rankSkillsIndex(loadSkillsIndex(file), [1, 0])[0]?.name).toBe('legacy');
  });

  test('validates sidecar truncation, hashes, and dimensions', async () => {
    const fixture = await indexedFixture();
    const sidecar = `${fixture.outputFile}.vectors.bin`;
    const original = readFileSync(sidecar);
    writeFileSync(sidecar, original.subarray(0, original.length - 1));
    expect(() => loadSkillsIndex(fixture.outputFile)).toThrow(/truncated/);
    writeFileSync(
      sidecar,
      Buffer.from(original.map((value, index) => (index === 0 ? value ^ 1 : value))),
    );
    expect(() => loadSkillsIndex(fixture.outputFile)).toThrow(/hash mismatch/);
    writeFileSync(sidecar, original);

    const manifest = JSON.parse(readFileSync(fixture.outputFile, 'utf8'));
    manifest.metadata.dimensions += 1;
    writeFileSync(fixture.outputFile, JSON.stringify(manifest));
    expect(() => loadSkillsIndex(fixture.outputFile)).toThrow(/dimension mismatch/);
  });

  test('fuses lexical and dense evidence, pins names, and abstains safely', async () => {
    const fixture = await indexedFixture();
    const rare = await searchSkillsIndex(fixture.index, 'check row-level security policy', {
      embedder: fixture.embedder,
    });
    expect(rare[0]?.name).toBe('postgres-reviewer');
    expect(rare[0]?.lexicalScore).toBeGreaterThan(0);

    const explicit = await searchSkillsIndex(fixture.index, 'please run pdf-reader now', {
      embedder: fixture.embedder,
    });
    expect(explicit[0]).toMatchObject({ name: 'pdf-reader', exactName: true });
    expect(new Set(explicit.map((match) => match.name)).size).toBe(explicit.length);

    expect(
      await searchSkillsIndex(fixture.index, 'compose sonnets about moonlight', {
        embedder: fixture.embedder,
      }),
    ).toEqual([]);
  });
});

describe('SkillsAgent semantic discovery', () => {
  test('default retrieval advisor tool creation supports call and stream chains', async () => {
    const fixture = await indexedFixture();
    const advisor = new SkillsRetrievalAdvisor({
      index: fixture.index,
      skills: fixture.skills,
      embedder: fixture.embedder,
      limit: 2,
    });
    const request = chatClientRequest(
      new Prompt('xpdf-reader then use pdf-reader', {
        toolCallbacks: [skillsTool({ skills: fixture.skills })],
      }),
    );
    const assertSelected = (nextRequest: typeof request) => {
      const description =
        nextRequest.prompt.options?.toolCallbacks?.[0]?.toolDefinition.description;
      expect(description).toContain('<name>pdf-reader</name>');
      expect(nextRequest.context.get('skills_retrieval')).toBeDefined();
    };
    const callChain: CallAdvisorChain = {
      callAdvisors: [],
      async nextCall(nextRequest) {
        assertSelected(nextRequest);
        return chatClientResponse(ChatResponse.of('call'));
      },
    };
    expect((await advisor.adviseCall(request, callChain)).chatResponse?.content).toBe('call');

    const streamChain: StreamAdvisorChain = {
      streamAdvisors: [],
      async *nextStream(nextRequest) {
        assertSelected(nextRequest);
        yield chatClientResponse(ChatResponse.of('stream'));
      },
    };
    const streamed = [];
    for await (const response of advisor.adviseStream(request, streamChain)) {
      streamed.push(response.chatResponse?.content);
    }
    expect(streamed).toEqual(['stream']);
  });

  test('fails clearly when semantic discovery is explicit and the index is missing', () => {
    const workspace = mkdtempSync(join(tmpdir(), 'skills-index-missing-'));
    expect(() =>
      SkillsAgent.builder()
        .chatModel(new ScriptedChatModel([]))
        .addSkills(testSkills())
        .workspace(workspace)
        .semanticDiscovery()
        .build(),
    ).toThrow(/Skills index does not exist/);
  });

  test('shows only top-k skills to the model and can still activate the selected body', async () => {
    const fixture = await indexedFixture();
    const model: ChatModel = new ScriptedChatModel([
      {
        respond: (prompt) => {
          const skillTool = prompt.options?.toolCallbacks?.find(
            (tool) => tool.toolDefinition.name === 'Skill',
          );
          expect(skillTool?.toolDefinition.description).toContain('<name>pdf-reader</name>');
          expect(skillTool?.toolDefinition.description).not.toContain('postgres-reviewer');
          return toolCallResponse([toolCall('skill-1', 'Skill', { command: 'pdf-reader' })]);
        },
      },
      {
        respond: (prompt) => {
          expect(JSON.stringify(prompt.messages)).toContain('Use the PDF parser.');
          return 'done';
        },
      },
    ]);

    const bundle = SkillsAgent.builder()
      .chatModel(model)
      .addSkills(fixture.skills)
      .semanticDiscovery({
        indexFile: fixture.outputFile,
        embedder: fixture.embedder,
        limit: 1,
      })
      .todos(false)
      .buildBundle();

    expect((await bundle.agent.chat('Extract the tables from this PDF.')).content).toBe('done');
    expect(bundle.toolbox.retrievalAdvisor).toBeDefined();
  });

  test('removes the Skill tool when calibrated retrieval abstains', async () => {
    const fixture = await indexedFixture();
    const diagnostics: unknown[] = [];
    const advisor = new SkillsRetrievalAdvisor({
      index: fixture.index,
      skills: fixture.skills,
      embedder: fixture.embedder,
      onDiagnostic: (diagnostic) => diagnostics.push(diagnostic),
    });
    const request = chatClientRequest(
      new Prompt('compose sonnets about moonlight', {
        toolCallbacks: [skillsTool({ skills: fixture.skills })],
      }),
    );
    const next = await advisor.before(request);
    expect(next.prompt.options?.toolCallbacks).toEqual([]);
    expect(next.context.get('skills_retrieval')).toEqual({ decision: 'abstained', matches: [] });
    expect(diagnostics).toMatchObject([
      {
        schema: '@di-framework/skills-retrieval-diagnostic',
        version: 1,
        decision: 'abstained',
        backend: 'local',
        matches: [],
      },
    ]);
  });
});

function float32Base64(values: readonly number[]): string {
  const bytes = Buffer.alloc(values.length * 4);
  values.forEach((value, index) => {
    bytes.writeFloatLE(value, index * 4);
  });
  return bytes.toString('base64');
}

function legacyEntry(name: string, vectors: readonly string[] = [float32Base64([1, 0])]) {
  return {
    kind: 'skill',
    name,
    description: `${name} description`,
    documentHash: 'hash',
    chunks: vectors.map((vector) => ({ source: 'document', vector })),
  };
}

/** Write a version-2 JSONL artifact with one metadata line and raw entry lines. */
function writeLegacyIndex(
  metadata: Record<string, unknown>,
  entries: readonly (object | string)[],
): string {
  const directory = mkdtempSync(join(tmpdir(), 'skills-index-legacy-'));
  const file = join(directory, 'legacy.jsonl');
  const header = {
    kind: '@di-framework/ai-utils/skills-index',
    version: 2,
    indexed: true,
    skillCount: 1,
    chunkCount: 1,
    threshold: 0,
    retrievalLimit: 1,
    chunkTokens: 256,
    chunkOverlapTokens: 32,
    scoring: 'frontmatter-guided-document-cosine-v1',
    vectorEncoding: 'float32-le-base64',
    catalogHash: 'legacy',
    model: 'fixture',
    revision: '1',
    embedderId: 'fixture@1',
    dimensions: 2,
    ...metadata,
  };
  const lines = entries.map((entry) => (typeof entry === 'string' ? entry : JSON.stringify(entry)));
  writeFileSync(file, `${[JSON.stringify(header), ...lines].join('\n')}\n`);
  return file;
}

type MutableManifest = {
  metadata: Record<string, unknown> & { scoringParameters: Record<string, number> };
  entries: Array<Record<string, unknown> & { chunks: Array<Record<string, unknown>> }>;
  lexical: Record<string, unknown> & { postings: Record<string, number[]> };
};

/** Build a valid version-3 artifact, apply one corruption, and return its path. */
async function corruptedManifest(mutate: (manifest: MutableManifest) => void): Promise<string> {
  const fixture = await indexedFixture();
  const manifest = JSON.parse(readFileSync(fixture.outputFile, 'utf8')) as MutableManifest;
  mutate(manifest);
  writeFileSync(fixture.outputFile, JSON.stringify(manifest));
  return fixture.outputFile;
}

function embedderReturning(
  embed: (texts: readonly string[]) => readonly Float32Array[],
  split: (text: string) => readonly string[] = (text) => [text],
): SkillEmbedder {
  return {
    id: 'scripted@1',
    model: 'scripted',
    revision: '1',
    embed: async (texts) => embed(texts),
    split: async (text) => split(text),
  };
}

describe('buildSkillsIndex failure modes', () => {
  test('rejects a chunk overlap that is not smaller than the chunk size', async () => {
    await expect(
      buildSkillsIndex({ skills: testSkills(), chunkTokens: 8, chunkOverlapTokens: 8 }),
    ).rejects.toMatchObject({
      operation: 'build',
      code: 'INVALID_OPTIONS',
      message: 'chunkOverlapTokens must be smaller than chunkTokens',
    });
  });

  test('classifies a missing SKILL.md source as SOURCE_NOT_FOUND', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-missing-source-'));
    await expect(
      buildSkillsIndex({
        files: [join(directory, 'absent', 'SKILL.md')],
        outputFile: join(directory, 'skills.json'),
      }),
    ).rejects.toMatchObject({
      operation: 'build',
      code: 'SOURCE_NOT_FOUND',
      message: expect.stringContaining('SKILL.md does not exist'),
    });
    expect(readdirSync(directory)).toEqual([]);
  });

  test('classifies embedder contract violations as EMBEDDING_FAILED', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-embedder-'));
    const outputFile = join(directory, 'skills.json');
    const build = (embedder: SkillEmbedder) =>
      buildSkillsIndex({ skills: testSkills(), outputFile, threshold: 0, embedder });

    await expect(
      build(embedderReturning((texts) => texts.slice(1).map(() => new Float32Array([1, 0])))),
    ).rejects.toMatchObject({
      code: 'EMBEDDING_FAILED',
      message: 'Skill embedder returned 2 vectors for a batch of 3',
    });
    await expect(
      build(
        embedderReturning((texts) =>
          texts.map((_, index) => new Float32Array(index === 0 ? [1, 0] : [1, 0, 0])),
        ),
      ),
    ).rejects.toMatchObject({
      code: 'EMBEDDING_FAILED',
      message: 'Skill embedding has 3 dimensions; expected 2',
    });
    expect(readdirSync(directory)).toEqual([]);
  });

  test('fails when the tokenizer yields no chunks for one of the skills', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-chunkless-'));
    const embedder = embedderReturning(
      (texts) => texts.map(() => new Float32Array([1, 0])),
      (text) => (text.includes('weather-reporter') ? [] : [text]),
    );
    await expect(
      buildSkillsIndex({
        skills: testSkills(),
        outputFile: join(directory, 'skills.json'),
        threshold: 0,
        embedder,
      }),
    ).rejects.toMatchObject({
      operation: 'build',
      code: 'OPERATION_FAILED',
      message: "Missing chunks for skill 'weather-reporter'",
    });
  });

  test('replaces a malformed existing artifact instead of reusing it', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-malformed-'));
    const outputFile = join(directory, 'skills.json');
    writeFileSync(outputFile, 'this is not a skills index');
    const embedder = new TestEmbedder();

    const result = await buildSkillsIndex({
      skills: testSkills(),
      outputFile,
      threshold: 2,
      embedder,
    });

    expect(result).toMatchObject({ indexed: true, skillCount: 3 });
    expect(result.unchanged).toBeUndefined();
    expect(embedder.calls).toBe(1);
    expect(loadSkillsIndex(outputFile).entries).toHaveLength(3);
  });

  test('reports WRITE_FAILED when a writer adapter does not acknowledge readiness', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-writer-'));
    const outputFile = join(directory, 'skills.json');
    const error = await buildSkillsIndex({
      skills: testSkills(),
      outputFile,
      threshold: 0,
      embedder: new TestEmbedder(),
      writer: {
        capabilities: new LocalSkillIndexWriter(outputFile).capabilities,
        replace: async (request) => ({
          ...request.metadata,
          ready: false,
          writtenVectors: 0,
        }),
      },
    }).then(
      () => undefined,
      (failure: unknown) => failure,
    );

    expect(error).toMatchObject({
      operation: 'build',
      code: 'WRITE_FAILED',
      message: 'Failed to write skills index',
      cause: { message: 'Skill index writer did not return a ready receipt' },
    });
    expect(readdirSync(directory)).toEqual([]);
  });

  test('reports WRITE_FAILED without leaving a temporary file when the manifest cannot be created', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-long-name-'));
    // The file name itself fits in a directory entry, but its temporary sibling does not.
    const outputFile = join(directory, `${'x'.repeat(240)}.json`);

    await expect(
      buildSkillsIndex({ skills: testSkills().slice(0, 1), outputFile, threshold: 5 }),
    ).rejects.toMatchObject({
      operation: 'build',
      code: 'WRITE_FAILED',
      cause: { code: 'ENAMETOOLONG' },
    });
    expect(readdirSync(directory)).toEqual([]);
  });

  test('local writer rejects vectors whose length differs from the declared dimensions', () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-writer-dimensions-'));
    const writer = new LocalSkillIndexWriter(join(directory, 'skills.json'));
    expect(() =>
      writer.replace({
        metadata: {
          indexVersion: 'index-1',
          catalogVersion: 'catalog-1',
          dimensions: 3,
          model: 'fixture',
          revision: '1',
          embedderId: 'fixture@1',
          scoring: 'cosine',
        },
        vectors: [
          {
            name: 'short',
            description: 'short vector',
            chunk: 0,
            source: 'document',
            embedding: new Float32Array([1, 0]),
          },
        ],
      }),
    ).toThrow("Skill 'short' vector has 2 dimensions; expected 3");
    expect(readdirSync(directory)).toEqual([]);
  });
});

describe('assertSkillsIndexCurrent drift details', () => {
  test('names an indexed skill that is no longer loaded', async () => {
    const fixture = await indexedFixture();
    expect(() => assertSkillsIndexCurrent(fixture.index, fixture.skills.slice(1))).toThrow(
      `Skills index is stale (indexed skill 'pdf-reader' is missing). Rebuild ${fixture.outputFile}`,
    );
  });

  test('detects a changed SKILL.md body even when the description is unchanged', async () => {
    const fixture = await indexedFixture();
    const [pdf, ...rest] = fixture.skills;
    if (!pdf) throw new Error('missing fixture skill');
    const edited = agentSkill({
      name: pdf.name,
      description: pdf.description,
      content: 'Use a different PDF parser.',
    });
    expect(() => assertSkillsIndexCurrent(fixture.index, [edited, ...rest])).toThrow(
      /SKILL\.md changed for 'pdf-reader'/,
    );
  });
});

describe('LocalSkillVectorSearch', () => {
  test('reports not-ready health for an artifact below its indexing threshold', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-not-ready-'));
    const outputFile = join(directory, 'skills.json');
    await buildSkillsIndex({ skills: testSkills(), outputFile, threshold: 10 });

    const search = new LocalSkillVectorSearch(outputFile);
    expect(await search.health()).toEqual({
      status: 'not-ready',
      message: 'The local index is below its indexing threshold',
    });
    await expect(search.query([1, 0, 0])).rejects.toThrow('Skill index is not ready');
  });

  test('rejects namespaces and query vectors with the wrong dimensions', async () => {
    const fixture = await indexedFixture();
    const search = new LocalSkillVectorSearch(fixture.index);
    await expect(search.query([1, 0, 0], { namespace: 'tenant-a' })).rejects.toThrow(
      'Local JSONL search does not support namespaces',
    );
    await expect(search.query([1, 0])).rejects.toThrow(
      'Query embedding has 2 dimensions; expected 3',
    );
  });

  test('orders equally scored chunks by skill name and then chunk position', async () => {
    const fixture = await indexedFixture();
    const vector = () => ({ source: 'document' as const, embedding: new Float32Array([1, 0, 0]) });
    const entry = (name: string, chunks: number) => ({
      kind: 'skill' as const,
      name,
      description: name,
      documentHash: name,
      chunks: Array.from({ length: chunks }, vector),
    });
    const search = new LocalSkillVectorSearch({
      metadata: fixture.index.metadata,
      entries: [entry('zeta', 1), entry('alpha', 3)],
    });

    const matches = await search.query([1, 0, 0], { limit: 4 });
    expect(matches.map((match) => `${match.name}#${match.chunk}`)).toEqual([
      'alpha#0',
      'alpha#1',
      'alpha#2',
      'zeta#0',
    ]);
  });
});

describe('skill index scoring edge cases', () => {
  test('refuses to compare vectors of different dimensions', async () => {
    expect(() => cosineSimilarity([1, 0], [1, 0, 0])).toThrow(
      'Cannot compare vectors with dimensions 2 and 3',
    );
    const fixture = await indexedFixture();
    const quantized = fixture.index.entries[0];
    if (!quantized) throw new Error('missing fixture entry');
    expect(() => scoreSkillsIndexEntry(quantized, [1, 0])).toThrow(
      'Cannot compare vectors with dimensions 2 and 3',
    );
  });

  test('pins several explicitly named skills in alphabetical order', async () => {
    const fixture = await indexedFixture();
    const matches = await searchSkillsIndex(
      fixture.index,
      'run weather-reporter, then pdf-reader',
      { embedder: fixture.embedder, limit: 3 },
    );
    expect(matches.map((match) => [match.name, match.exactName])).toEqual([
      ['pdf-reader', true],
      ['weather-reporter', true],
      ['postgres-reviewer', false],
    ]);
  });

  test('defaults to a Transformers.js embedder pinned to the indexed model and revision', async () => {
    const fixture = await indexedFixture();
    // The fixture was built by another embedder, so the default one is rejected before any model loads.
    await expect(searchSkillsIndex(fixture.index, 'extract a PDF table')).rejects.toThrow(
      'Skills index uses test-embedding-model@test-revision, but the query embedder uses transformers.js@4.2.0:test-embedding-model@test-revision:',
    );
  });
});

describe('loadSkillsIndex version-2 validation', () => {
  test('rejects empty and unparseable artifacts', () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-empty-'));
    const file = join(directory, 'index.jsonl');
    writeFileSync(file, '\n  \n');
    expect(() => loadSkillsIndex(file)).toThrow(`Skills index is empty: ${file}`);
    writeFileSync(file, 'not json\n');
    expect(() => loadSkillsIndex(file)).toThrow(`Invalid JSON at ${file}:1`);

    const brokenEntry = writeLegacyIndex({}, ['{"kind":']);
    expect(() => loadSkillsIndex(brokenEntry)).toThrow(`Invalid JSON at ${brokenEntry}:2`);
  });

  test('rejects metadata that is incomplete or self-contradictory', () => {
    expect(() => loadSkillsIndex(writeLegacyIndex({ retrievalLimit: 0 }, []))).toThrow(
      /Invalid skills index metadata/,
    );
    expect(() =>
      loadSkillsIndex(writeLegacyIndex({ model: undefined }, [legacyEntry('legacy')])),
    ).toThrow(/Indexed skills metadata is missing model or chunk information/);
    expect(() => loadSkillsIndex(writeLegacyIndex({ indexed: false, skillCount: 1 }, []))).toThrow(
      /Non-indexed skills metadata declares chunks/,
    );
  });

  test('rejects entries that disagree with the metadata counts', () => {
    expect(() =>
      loadSkillsIndex(
        writeLegacyIndex({ indexed: false, chunkCount: 0 }, [legacyEntry('unexpected')]),
      ),
    ).toThrow(/Non-indexed skills artifact contains vector entries/);
    expect(() =>
      loadSkillsIndex(writeLegacyIndex({ skillCount: 2, chunkCount: 2 }, [legacyEntry('only')])),
    ).toThrow(/contains 1 entries but metadata declares 2/);
    expect(() =>
      loadSkillsIndex(writeLegacyIndex({ chunkCount: 2 }, [legacyEntry('single-chunk')])),
    ).toThrow(/contains 1 chunks but metadata declares 2/);
    expect(() =>
      loadSkillsIndex(
        writeLegacyIndex({ skillCount: 2, chunkCount: 2 }, [
          legacyEntry('twin'),
          legacyEntry('twin'),
        ]),
      ),
    ).toThrow(/Duplicate skill 'twin'/);
  });

  test('rejects malformed entries, chunks, and vector payloads with their line number', () => {
    const load = (entry: object) => () => loadSkillsIndex(writeLegacyIndex({}, [entry]));
    expect(load({ ...legacyEntry('wrong-kind'), kind: 'plugin' })).toThrow(
      /Invalid skill index entry at .*legacy\.jsonl:2/,
    );
    expect(
      load({ ...legacyEntry('wrong-source'), chunks: [{ source: 'summary', vector: 'AAAA' }] }),
    ).toThrow(/Invalid skill chunk at .*legacy\.jsonl:2/);
    expect(load(legacyEntry('not-base64', ['!!!!']))).toThrow(
      /Invalid base64 vector at .*legacy\.jsonl:2/,
    );
    expect(load(legacyEntry('short-vector', [float32Base64([1])]))).toThrow(
      /Invalid vector length at .*legacy\.jsonl:2; got 4 bytes, expected 8/,
    );
    expect(load(legacyEntry('non-finite', [float32Base64([1, Number.NaN])]))).toThrow(
      /Non-finite vector value at .*legacy\.jsonl:2/,
    );
  });
});

describe('loadSkillsIndex version-3 validation', () => {
  test('rejects invalid scoring parameters and missing sidecar metadata', async () => {
    const scoring = await corruptedManifest((manifest) => {
      manifest.metadata.scoringParameters.rrfK = 0;
    });
    expect(() => loadSkillsIndex(scoring)).toThrow(
      `Invalid skills index scoring parameters: ${scoring}`,
    );

    const sidecarMetadata = await corruptedManifest((manifest) => {
      delete manifest.metadata.vectorHash;
    });
    expect(() => loadSkillsIndex(sidecarMetadata)).toThrow(
      `Indexed skills metadata is missing vector sidecar information: ${sidecarMetadata}`,
    );
  });

  test('rejects an indexed manifest whose vector sidecar was deleted', async () => {
    const fixture = await indexedFixture();
    unlinkSync(`${fixture.outputFile}.vectors.bin`);
    expect(() => loadSkillsIndex(fixture.outputFile)).toThrow(
      `Skills index vector sidecar is missing: ${fixture.outputFile}.vectors.bin`,
    );
  });

  test('rejects a non-indexed manifest that still lists entries', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'skills-index-v3-small-'));
    const outputFile = join(directory, 'skills.json');
    await buildSkillsIndex({ skills: testSkills(), outputFile, threshold: 10 });
    const manifest = JSON.parse(readFileSync(outputFile, 'utf8')) as { entries: unknown[] };
    manifest.entries.push({ kind: 'skill', name: 'stray' });
    writeFileSync(outputFile, JSON.stringify(manifest));

    expect(() => loadSkillsIndex(outputFile)).toThrow(
      `Non-indexed skills artifact contains entries: ${outputFile}`,
    );
  });

  test('rejects malformed entries, vector references, and mismatched counts', async () => {
    const entry = await corruptedManifest((manifest) => {
      const second = manifest.entries[1];
      if (second) second.kind = 'plugin';
    });
    expect(() => loadSkillsIndex(entry)).toThrow(`Invalid skill index entry 1 in ${entry}`);

    const reference = await corruptedManifest((manifest) => {
      const chunk = manifest.entries[0]?.chunks[0];
      if (chunk) chunk.offset = 9;
    });
    expect(() => loadSkillsIndex(reference)).toThrow(
      `Invalid skill vector reference for 'pdf-reader' in ${reference}`,
    );

    const counts = await corruptedManifest((manifest) => {
      manifest.metadata.skillCount = 2;
    });
    expect(() => loadSkillsIndex(counts)).toThrow(
      `Skills index manifest counts do not match metadata: ${counts}`,
    );
  });

  test('rejects a corrupted lexical index', async () => {
    const shape = await corruptedManifest((manifest) => {
      manifest.lexical.averageDocumentLength = 0;
    });
    expect(() => loadSkillsIndex(shape)).toThrow(`Invalid skills lexical index: ${shape}`);

    const oddPosting = await corruptedManifest((manifest) => {
      manifest.lexical.postings.pdf = [0];
    });
    expect(() => loadSkillsIndex(oddPosting)).toThrow(
      `Invalid lexical posting 'pdf' in ${oddPosting}`,
    );

    const unknownDocument = await corruptedManifest((manifest) => {
      manifest.lexical.postings.pdf = [3, 1];
    });
    expect(() => loadSkillsIndex(unknownDocument)).toThrow(
      `Invalid lexical posting 'pdf' in ${unknownDocument}`,
    );
  });
});
