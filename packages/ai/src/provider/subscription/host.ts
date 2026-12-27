/**
 * Runtime probe for the subscription CLI loop, which needs `Bun.spawn`.
 * It sits behind an object so tests can simulate a host without Bun; the
 * `Bun` global itself cannot be removed or shadowed under `bun test`.
 */
export const subscriptionHost = {
  hasBun: (): boolean => typeof Bun !== 'undefined',
};
