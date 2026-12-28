# KLYVRA 10.26 RC — unified Shopkeeper

New Shopkeeper projects use one original offline game. The Adventure prototype is retained for legacy workspaces, not developed as a second game. The old dialog creation command for Adventure now creates the unified Shopkeeper instead.

## Playable loop

- Kрамниця: limited daily demand for potions, herbs and ore; an atomic potion wholesale/sales plan; stock capacity upgrades.
- Ринкова площа: stock purchases, relationship-based price reduction, equipment upgrades.
- Гільдія: daily potion order, guard dialogue and a one-completion forest quest.
- Лісова стежка: up to two daily encounters, six attacks including magic, defense, healing from inventory, retreat and a deterministic survival forecast. Victories give XP, gold and a saleable resource; defeat returns the player to the inn.
- Таверна: conversations and recovery. Sleeping at the inn or shop advances the day and replenishes demand.
- All systems share one validated state. The same potion can be sold or consumed, and loot can be sold. A quest cannot be redeemed more than once. Trade and travel are locked during combat.
- Save schema v4 supports legacy Shopkeeper v1–3, project ID isolation, localStorage and JSON import/export. A malformed or foreign save cannot replace the current state.

## Studio commands

- `Створи гру Shopkeeper: Назва`
- `Онови Shopkeeper`: only upgrades an exact unchanged legacy starter, retaining the same project ID and a backup. Custom changes and different historical templates are not overwritten.
- `Признач спрайт ID NPC guard`, `merchant`, or `innkeeper`: candidate must match the designated original profile (guard, klyvra_dark_elf, bartender), be explicitly human-approved, hash-verified and technically valid. The game loads the local PNG by hash; the integration rolls back on failed browser check. It never grants LoRA training approval.
- `Перевір проєкт`: checks JS syntax and a connected trade→quest→combat→loot→save→reload flow in a fresh browser.

New artwork is intentionally not bundled until approved. The current UI uses original simple color treatments, not copied screenshots. No final installer is authorized by a technical pass alone. Existing custom projects are not automatically migrated. Browser storage may be origin/path-specific; portable JSON files are the transfer mechanism. The offline demo is a playable prototype, not a complete commercial release.
