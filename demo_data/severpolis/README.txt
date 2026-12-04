Демо-данные по вымышленным документам АО «СеверПолис».
Черновики правил и параметры полиса составлены ВРУЧНУЮ, а не нейросетью.
Годятся для проверки склейки и экрана. Для метрик извлечения не использовать.

Сборка:
assemble([
  {"doc_id": "severpolis_rules", "doc_role": "rules",  "clauses": rules_clauses,  "rule_drafts": rules_drafts},
  {"doc_id": "severpolis_demo",  "doc_role": "policy", "clauses": policy_clauses, "rule_drafts": {}},
], policy_terms=policy_terms)
