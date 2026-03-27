# Changelog

> **Правило:** после каждого изменения — коммит и пуш.
>
> ```bash
> git add -p                        # просмотри что меняешь
> git commit -m "описание изменений"
> git push
> ```

---

## [0.6.0] — 2026-03-27

### Добавлено
- Начальный релиз на GitHub
- Paper / semi-auto-live / live режимы торговли
- 13-шаговый риск-менеджер (drawdown, daily loss, loss streak, exposure и др.)
- Определение рыночного режима: TREND / RANGE / HIGH_VOL / NO_TRADE
- Стратегии: EMA crossover, Bollinger Bands, Breakout, Momentum, RSI Reversal
- Подтверждение сделок через Telegram (semi_auto_live)
- Опциональный ML-фильтр сигналов (GradientBoosting)
- Streamlit дашборд — 6 страниц мониторинга
- SQLite аудит-трейл — 12 таблиц
- Offline research pipeline: сбор данных → фичи → обучение → бэктест
- `.env.example` — шаблон конфига без секретов

---

<!-- Следующий релиз — копируй блок ниже и заполняй: -->
<!--
## [0.7.0] — YYYY-MM-DD

### Добавлено
-

### Изменено
-

### Исправлено
-
-->
