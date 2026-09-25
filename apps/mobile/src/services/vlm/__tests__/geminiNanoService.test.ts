/**
 * Unit tests for geminiNanoService — Tier 0 Gemini Nano food identification.
 *
 * Tests cover: single-call success, truncation salvage, retry on transient errors,
 * multi-pass fallback for multi-dish photos, discovery format handling,
 * and availability caching.
 */

jest.mock('gemini-nano');

let geminiNanoService: typeof import('../geminiNanoService')['geminiNanoService'];
let salvageTruncatedJson: typeof import('../geminiNanoService')['salvageTruncatedJson'];
let mockModule: typeof import('../../../__mocks__/gemini-nano')['geminiNanoModule'];

beforeEach(() => {
  jest.resetModules();
  jest.mock('gemini-nano');
  const service = require('../geminiNanoService');
  const mock = require('gemini-nano');
  geminiNanoService = service.geminiNanoService;
  salvageTruncatedJson = service.salvageTruncatedJson;
  mockModule = mock.geminiNanoModule;
});

describe('identify()', () => {
  it('single-call: parses valid single-dish response', async () => {
    const json = JSON.stringify({
      dishes: [{ name: 'pad thai', cuisine: 'Thai', recipe_name: 'Pad Thai', ingredients: [{ name: 'noodles', amount_g: 200 }] }],
    });
    mockModule.identifyFood.mockResolvedValue(json);

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(1);
    expect(result.dishes[0].name).toBe('pad thai');
    expect(mockModule.identifyFood).toHaveBeenCalledTimes(1);
  });

  it('single-call: parses valid multi-dish response when it fits in 256 tokens', async () => {
    const json = JSON.stringify({
      dishes: [
        { name: 'sushi', cuisine: 'Japanese', ingredients: [{ name: 'rice', amount_g: 120 }] },
        { name: 'miso', cuisine: 'Japanese', ingredients: [{ name: 'tofu', amount_g: 50 }] },
      ],
    });
    mockModule.identifyFood.mockResolvedValue(json);

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(2);
    expect(mockModule.identifyFood).toHaveBeenCalledTimes(1);
  });

  it('retries on transient ERROR and succeeds on second attempt', async () => {
    const json = JSON.stringify({
      dishes: [{ name: 'sushi', cuisine: 'Japanese', ingredients: [{ name: 'rice', amount_g: 120 }] }],
    });
    mockModule.identifyFood
      .mockResolvedValueOnce('ERROR:GenAiException:code=4:policy check failed')
      .mockResolvedValueOnce(json);

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(1);
    expect(result.dishes[0].name).toBe('sushi');
    expect(mockModule.identifyFood).toHaveBeenCalledTimes(2);
  });

  it('returns empty after all retries fail', async () => {
    mockModule.identifyFood.mockResolvedValue('ERROR:GenAiException:code=4:policy');

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result).toEqual({ dishes: [] });
    expect(mockModule.identifyFood).toHaveBeenCalledTimes(2);
  });

  it('truncated single-call falls through to multi-pass', async () => {
    // Single-call returns truncated (doesn't end with })
    const truncated = '{"dishes":[{"name":"curry","cuisine":"Indian","recipe_name":"Curry","ingredients":[{"name":"chicken","amount_g":200},{"name":"onion","amount_g":50';
    mockModule.identifyFood.mockResolvedValueOnce(truncated);
    // Discovery finds the dish
    mockModule.identifyFood.mockResolvedValueOnce('{"dishes":["curry"]}');
    // Detail pass
    mockModule.identifyFood.mockResolvedValueOnce(
      '{"name":"curry","cuisine":"Indian","recipe_name":"Curry","ingredients":[{"name":"chicken","amount_g":200},{"name":"onion","amount_g":50}]}',
    );

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(1);
    expect(result.dishes[0].name).toBe('curry');
    // 3 calls: single-call (truncated), discovery, detail
    expect(mockModule.identifyFood).toHaveBeenCalledTimes(3);
  });

  it('multi-pass: falls back when single-call truncates multi-dish', async () => {
    // Single-call returns truncated multi-dish (second dish has no ingredients)
    const truncatedMulti = JSON.stringify({
      dishes: [
        { name: 'sushi', cuisine: 'Japanese', recipe_name: 'Sushi', ingredients: [{ name: 'rice', amount_g: 120 }] },
        { name: 'miso', cuisine: 'Japanese', recipe_name: 'Miso' },  // no ingredients — truncated
      ],
    });
    mockModule.identifyFood.mockResolvedValueOnce(truncatedMulti);

    // Discovery pass returns dish names as strings
    mockModule.identifyFood.mockResolvedValueOnce('{"dishes":["sushi","miso soup"]}');

    // Detail passes
    mockModule.identifyFood.mockResolvedValueOnce(
      '{"name":"sushi","cuisine":"Japanese","recipe_name":"Salmon Sushi","ingredients":[{"name":"rice","amount_g":120},{"name":"salmon","amount_g":80}]}',
    );
    mockModule.identifyFood.mockResolvedValueOnce(
      '{"name":"miso soup","cuisine":"Japanese","recipe_name":"Miso Soup","ingredients":[{"name":"tofu","amount_g":50},{"name":"wakame","amount_g":10}]}',
    );

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(2);
    expect(result.dishes[0].name).toBe('sushi');
    expect(result.dishes[1].name).toBe('miso soup');
  });

  it('multi-pass: handles discovery returning objects instead of strings', async () => {
    // Single call returns empty (no food found initially)
    mockModule.identifyFood.mockResolvedValueOnce('{"dishes":[]}');

    // Discovery returns objects (model ignores our string format hint)
    mockModule.identifyFood.mockResolvedValueOnce(
      '{"dishes":[{"name":"ramen"},{"name":"gyoza"}]}',
    );

    // Detail passes
    mockModule.identifyFood.mockResolvedValueOnce(
      '{"name":"ramen","cuisine":"Japanese","recipe_name":"Ramen","ingredients":[{"name":"noodles","amount_g":200}]}',
    );
    mockModule.identifyFood.mockResolvedValueOnce(
      '{"name":"gyoza","cuisine":"Japanese","recipe_name":"Gyoza","ingredients":[{"name":"pork","amount_g":60}]}',
    );

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(2);
    expect(result.dishes[0].name).toBe('ramen');
    expect(result.dishes[1].name).toBe('gyoza');
  });

  it('captures raw output including multi-pass responses', async () => {
    mockModule.identifyFood.mockResolvedValueOnce('{"dishes":[]}');
    mockModule.identifyFood.mockResolvedValueOnce('{"dishes":["rice"]}');
    mockModule.identifyFood.mockResolvedValueOnce(
      '{"name":"rice","cuisine":"Asian","recipe_name":"Rice","ingredients":[{"name":"rice","amount_g":200}]}',
    );

    await geminiNanoService.identify('file:///photo.jpg');

    const raw = geminiNanoService.getLastRawOutput();
    expect(raw).toContain('---DISCOVERY---');
    expect(raw).toContain('---DETAIL:rice---');
  });

  it('returns empty when model finds no food', async () => {
    mockModule.identifyFood.mockResolvedValue('{"dishes":[]}');

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result).toEqual({ dishes: [] });
  });

  it('returns { dishes: [] } on unparseable garbage', async () => {
    mockModule.identifyFood.mockResolvedValue('not json at all');

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result).toEqual({ dishes: [] });
  });

  it('strips markdown code fences from response', async () => {
    const fenced = '```json\n{"dishes":[{"name":"mochi donuts","cuisine":"Japanese","recipe_name":"Mochi Donuts","ingredients":[{"name":"mochi","amount_g":100}]}]}\n```';
    mockModule.identifyFood.mockResolvedValue(fenced);

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(1);
    expect(result.dishes[0].name).toBe('mochi donuts');
    expect(mockModule.identifyFood).toHaveBeenCalledTimes(1);
  });

  it('strips markdown fences with no language tag', async () => {
    const fenced = '```\n{"dishes":[{"name":"rice","cuisine":"Asian","ingredients":[{"name":"rice","amount_g":200}]}]}\n```';
    mockModule.identifyFood.mockResolvedValue(fenced);

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(1);
    expect(result.dishes[0].name).toBe('rice');
  });
});

describe('structured output path', () => {
  const structuredJson = JSON.stringify({
    dishes: [{ name: 'greek salad', cuisine: 'Greek', ingredients: [{ name: 'feta', amount_g: 50 }] }],
  });

  function enableStructured(): void {
    mockModule.getModelInfo.mockResolvedValue(
      JSON.stringify({
        previewStatus: 'available',
        stableStatus: 'available',
        structuredOutput: true,
        baseModel: 'nano-v4',
        tokenLimit: 4096,
      }),
    );
  }

  it('uses identifyFoodStructured when device supports it', async () => {
    enableStructured();
    mockModule.identifyFoodStructured.mockResolvedValue(structuredJson);

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(1);
    expect(result.dishes[0].name).toBe('greek salad');
    expect(mockModule.identifyFoodStructured).toHaveBeenCalledTimes(1);
    expect(mockModule.identifyFood).not.toHaveBeenCalled();
  });

  it('falls back to legacy path when structured returns ERROR', async () => {
    enableStructured();
    mockModule.identifyFoodStructured.mockResolvedValue('ERROR:GenAiException:code=-105:invalid value');
    const legacy = JSON.stringify({
      dishes: [{ name: 'ramen', cuisine: 'Japanese', ingredients: [{ name: 'noodles', amount_g: 200 }] }],
    });
    mockModule.identifyFood.mockResolvedValue(legacy);

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes).toHaveLength(1);
    expect(result.dishes[0].name).toBe('ramen');
    expect(mockModule.identifyFood).toHaveBeenCalledTimes(1);
  });

  it('falls back to legacy path when structured output unsupported', async () => {
    mockModule.getModelInfo.mockResolvedValue(
      JSON.stringify({ previewStatus: 'unavailable', stableStatus: 'available', structuredOutput: false, baseModel: 'nano-v2', tokenLimit: 4352 }),
    );
    const legacy = JSON.stringify({
      dishes: [{ name: 'curry', cuisine: null, ingredients: [{ name: 'rice', amount_g: 150 }] }],
    });
    mockModule.identifyFood.mockResolvedValue(legacy);

    const result = await geminiNanoService.identify('file:///photo.jpg');

    expect(result.dishes[0].name).toBe('curry');
    expect(mockModule.identifyFoodStructured).not.toHaveBeenCalled();
  });

  it('caches getModelInfo per session', async () => {
    enableStructured();
    mockModule.identifyFoodStructured.mockResolvedValue(structuredJson);

    await geminiNanoService.identify('file:///photo.jpg');
    await geminiNanoService.identify('file:///photo2.jpg');

    expect(mockModule.getModelInfo).toHaveBeenCalledTimes(1);
  });
});

describe('isAvailable()', () => {
  it('caches availability (calls native only once)', async () => {
    mockModule.checkAvailability.mockResolvedValue('available');

    const first = await geminiNanoService.isAvailable();
    const second = await geminiNanoService.isAvailable();

    expect(first).toBe(true);
    expect(second).toBe(true);
    expect(mockModule.checkAvailability).toHaveBeenCalledTimes(1);
  });

  it('returns false when unavailable', async () => {
    mockModule.checkAvailability.mockResolvedValue('not_supported');
    expect(await geminiNanoService.isAvailable()).toBe(false);
  });
});

describe('salvageTruncatedJson()', () => {
  it('returns complete JSON as-is', () => {
    expect(salvageTruncatedJson('{"a":1}')).toBe('{"a":1}');
  });

  it('trims and closes brackets', () => {
    // Truncated after a complete ingredient object
    const result = salvageTruncatedJson('{"dishes":[{"name":"rice","ingredients":[{"name":"grain","amount_g":200}]},{"name":"chicken","ingre');
    expect(() => JSON.parse(result)).not.toThrow();
    const parsed = JSON.parse(result);
    expect(parsed.dishes[0].name).toBe('rice');
  });

  it('handles no braces', () => {
    expect(salvageTruncatedJson('no json here')).toBe('no json here');
  });

  it('closes nested brackets after complete array element', () => {
    // Truncated after a complete ingredient array but before dish closes
    const result = salvageTruncatedJson('{"dishes":[{"name":"a","ingredients":[{"name":"b","amount_g":100}]}');
    expect(() => JSON.parse(result)).not.toThrow();
    const parsed = JSON.parse(result);
    expect(parsed.dishes[0].name).toBe('a');
  });
});
