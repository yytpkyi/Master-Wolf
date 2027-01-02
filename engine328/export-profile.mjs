// Apply the same per-character potential and cultivation as the JS trainer.
import fs from "node:fs";

const opening = JSON.parse(fs.readFileSync(process.env.SH_TRAIN_OPENING, "utf8"));
export const profile = opening.operatorProfile;

export function applyTrainingProfile(player, data) {
  const { potentialSixStar, potentialOther, cultivate } = profile;
  const rarities = new Map();
  for (const rec of Object.values(data.chess ?? {})) {
    if (rec?.charId && Number.isInteger(rec.rarity)) rarities.set(rec.charId, rec.rarity);
  }
  const diy = data.backups?.diy;
  for (const charId of diy?.ownedPool ?? []) {
    const rarity = diy.operators?.[charId]?.rarity;
    if (Number.isInteger(rarity)) rarities.set(charId, rarity);
  }
  for (const { charId } of Object.values(opening.diy)) {
    if (!rarities.has(charId)) throw new Error(`Fixed operator has no rarity: ${charId}`);
  }
  player.ops = Object.freeze(Object.fromEntries([...rarities].map(([charId, rarity]) => [
    charId,
    Object.freeze({ potential: rarity === 6 ? potentialSixStar : potentialOther, cultivate: rarity === 6 ? cultivate : profile.cultivateOther }),
  ])));
}
