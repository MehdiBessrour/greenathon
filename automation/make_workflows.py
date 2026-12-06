# -*- coding: utf-8 -*-
"""
make_workflows.py — génère les 2 workflows n8n (JSON importables) de l'agent scientifique :
  scientific_agent_workflow.json   orchestration complète (webhook -> santé -> plan -> boucle -> mesures -> précision -> analyse)
  error_handler_workflow.json      workflow d'erreur séparé (journalise l'erreur et met l'agent en « Échec »)
n8n n'appelle que le Lab API local (http://127.0.0.1:8787) : aucune clé SSH ni identifiant dans n8n.
Usage :  python work/automation/make_workflows.py
"""
import json
import os

AUTO = os.path.dirname(os.path.abspath(__file__))
API = "http://127.0.0.1:8787"
AGENT_ID, ERR_ID = "GrnLabAgent00001", "GrnLabErrors0001"


def node(name, typ, ver, pos, params, **extra):
    n = {"parameters": params, "name": name, "type": typ, "typeVersion": ver, "position": pos, "id": name.replace(" ", "_")}
    n.update(extra)
    return n


def http(name, pos, method, path, body=None, timeout=60000, **extra):
    p = {"method": method, "url": API + path, "options": {"timeout": timeout}}
    if body is not None:
        p.update(sendBody=True, specifyBody="json", jsonBody=body)
    return node(name, "n8n-nodes-base.httpRequest", 4.2, pos, p, **extra)


def iff(name, pos, left, op_type, op, right=None):
    cond = {"id": name, "leftValue": left, "operator": {"type": op_type, "operation": op}}
    if right is None:
        cond["operator"]["singleValue"] = True
    else:
        cond["rightValue"] = right
    return node(name, "n8n-nodes-base.if", 2, pos, {"conditions": {
        "options": {"caseSensitive": True, "leftValue": "", "typeValidation": "loose"},
        "conditions": [cond], "combinator": "and"}, "options": {}})


nodes = [
    node("Webhook (tableau de bord)", "n8n-nodes-base.webhook", 2, [0, 300],
         {"httpMethod": "POST", "path": "greenathon-lab", "responseMode": "onReceived", "options": {}}, webhookId="greenathon-lab"),
    node("Valider la demande", "n8n-nodes-base.code", 2, [220, 300], {"jsCode": """
// Validation déterministe : 640x640 et batch 1 obligatoires ; l'identifiant vient du Lab API
const b = $input.first().json.body || {};
const c = b.config || {};
if ((c.image_size ?? 640) !== 640 || (c.batch_size ?? 1) !== 1) throw new Error('640x640 et batch 1 obligatoires');
if (!b.experiment_id) throw new Error('experiment_id manquant');
return [{ json: { experiment_id: b.experiment_id, config: c } }];"""}),
    http("Santé de la Pi", [440, 300], "GET", "/api/health", timeout=30000),
    iff("Pi joignable ?", [660, 300], "={{ $json.connexion }}", "boolean", "true"),
    http("Journal : Pi injoignable", [880, 500], "POST", "/api/log",
         '={{ JSON.stringify({msg: "n8n : Pi injoignable, campagne arrêtée", niveau: "erreur", status: "Échec"}) }}'),
    http("Planifier les expériences", [880, 300], "POST", "/api/plan",
         "={{ JSON.stringify({config: $('Valider la demande').first().json.config}) }}"),
    node("Une configuration par item", "n8n-nodes-base.code", 2, [1100, 300], {"jsCode": """
// Le planificateur renvoie les configs réellement mesurables ; une par item pour la boucle
return $input.first().json.configs.map(c => ({ json: c }));"""}),
    node("Boucle (1 par 1)", "n8n-nodes-base.splitInBatches", 3, [1320, 300], {"batchSize": 1, "options": {}}),
    http("Continuer ?", [1540, 160], "GET", "/api/should_continue", timeout=10000),
    iff("Pas annulé ?", [1760, 160], "={{ $json.continuer }}", "boolean", "true"),
    http("Température / santé", [1980, 160], "GET", "/api/health", timeout=30000),
    iff("Simulation drone en cours ?", [2090, 160], "={{ $json.simulation_en_cours }}", "boolean", "true"),
    http("Journal : simulation en cours", [2090, -60], "POST", "/api/log",
         '={{ JSON.stringify({msg: "n8n : simulation drone (Live Monitor) en cours sur la Pi, mesure reportée (une seule inférence à la fois)", niveau: "info", status: "En attente (simulation)"}) }}'),
    node("Attendre 30 s (simulation)", "n8n-nodes-base.wait", 1.1, [2310, -60], {"amount": 30}, webhookId="grn-wait-sim"),
    iff("Refroidir ? (>= 70 °C)", [2200, 160], "={{ $json.temp_c }}", "number", "gte", 70),
    node("Attendre 60 s (refroidissement)", "n8n-nodes-base.wait", 1.1, [2420, 340], {"amount": 60}, webhookId="grn-wait"),
    http("Mesure réelle sur la Pi", [2420, 60], "POST", "/api/run",
         "={{ JSON.stringify({experiment_id: $('Valider la demande').first().json.experiment_id, config: $('Boucle (1 par 1)').first().json}) }}",
         timeout=900000),
    node("Valider le résultat", "n8n-nodes-base.code", 2, [2640, 60], {"jsCode": """
// Décision bornée : on garde les mesures réelles ; échec ou instabilité sont signalés (jamais de valeur inventée)
const r = $input.first().json;
let note = r.ok ? 'ok' : ('échec : ' + (r.erreur || 'inconnu'));
if (r.ok && r.cv_latence !== undefined && r.cv_latence > 0.15) note = 'instable (CV latence ' + r.cv_latence + ')';
return [{ json: { config: r.config ? r.config.id : null, threads: r.config ? r.config.threads : null, fps: r.fps ?? null,
                  p95: r.lat_p95_ms ?? null, j_par_image: r.j_par_image ?? null, note } }];"""}),
    node("Modèles mesurés", "n8n-nodes-base.code", 2, [1540, 520], {"jsCode": """
// Précision par couple modèle/format (indépendante du nombre de threads) : une requête par modèle
const cfgs = $('Planifier les expériences').first().json.configs;
const dirs = [...new Set(cfgs.map(c => c.dir))];
return dirs.map(d => ({ json: { model_dir: d } }));"""}),
    http("Précision (validation)", [1760, 520], "POST", "/api/accuracy", "={{ JSON.stringify({model_dir: $json.model_dir}) }}",
         timeout=900000),
    http("Analyse : stats, ablation, Pareto", [1980, 520], "POST", "/api/analyze",
         "={{ JSON.stringify({experiment_id: $('Valider la demande').first().json.experiment_id}) }}", timeout=300000,
         executeOnce=True),
    http("Journal : fin", [2200, 520], "POST", "/api/log",
         '={{ JSON.stringify({msg: "n8n : campagne terminée, recommandation = " + JSON.stringify($json.recommandations)}) }}',
         executeOnce=True),
]
C = lambda a, b, out=0: (a, b, out)
links = [C("Webhook (tableau de bord)", "Valider la demande"), C("Valider la demande", "Santé de la Pi"),
         C("Santé de la Pi", "Pi joignable ?"), C("Pi joignable ?", "Planifier les expériences", 0),
         C("Pi joignable ?", "Journal : Pi injoignable", 1), C("Planifier les expériences", "Une configuration par item"),
         C("Une configuration par item", "Boucle (1 par 1)"),
         C("Boucle (1 par 1)", "Modèles mesurés", 0), C("Boucle (1 par 1)", "Continuer ?", 1),
         C("Continuer ?", "Pas annulé ?"), C("Pas annulé ?", "Température / santé", 0), C("Pas annulé ?", "Modèles mesurés", 1),
         C("Température / santé", "Simulation drone en cours ?"),
         C("Simulation drone en cours ?", "Journal : simulation en cours", 0), C("Simulation drone en cours ?", "Refroidir ? (>= 70 °C)", 1),
         C("Journal : simulation en cours", "Attendre 30 s (simulation)"), C("Attendre 30 s (simulation)", "Température / santé"), C("Refroidir ? (>= 70 °C)", "Attendre 60 s (refroidissement)", 0),
         C("Refroidir ? (>= 70 °C)", "Mesure réelle sur la Pi", 1), C("Attendre 60 s (refroidissement)", "Température / santé"),
         C("Mesure réelle sur la Pi", "Valider le résultat"), C("Valider le résultat", "Boucle (1 par 1)"),
         C("Modèles mesurés", "Précision (validation)"), C("Précision (validation)", "Analyse : stats, ablation, Pareto"),
         C("Analyse : stats, ablation, Pareto", "Journal : fin")]
connections = {}
for a, b, out in links:
    lst = connections.setdefault(a, {"main": []})["main"]
    while len(lst) <= out:
        lst.append([])
    lst[out].append({"node": b, "type": "main", "index": 0})

agent = {"id": AGENT_ID, "name": "GREENATHON — Agent scientifique (P6)", "nodes": nodes, "connections": connections,
         "active": True, "settings": {"executionOrder": "v1", "timezone": "Africa/Tunis", "errorWorkflow": ERR_ID,
                                      "saveManualExecutions": True},
         "pinData": {}, "meta": {"templateCredsSetupCompleted": True}, "tags": []}
err = {"id": ERR_ID, "name": "GREENATHON — Gestion des erreurs", "active": True,
       "nodes": [node("Error Trigger", "n8n-nodes-base.errorTrigger", 1, [0, 0], {}),
                 http("Journal : erreur", [240, 0], "POST", "/api/log",
                      '={{ JSON.stringify({msg: "n8n ERREUR dans « " + $json.execution.lastNodeExecuted + " » : " + $json.execution.error.message, niveau: "erreur", status: "Échec"}) }}')],
       "connections": {"Error Trigger": {"main": [[{"node": "Journal : erreur", "type": "main", "index": 0}]]}},
       "settings": {"executionOrder": "v1", "timezone": "Africa/Tunis"}, "pinData": {}, "tags": []}
json.dump(agent, open(os.path.join(AUTO, "scientific_agent_workflow.json"), "w"), indent=2, ensure_ascii=False)
json.dump(err, open(os.path.join(AUTO, "error_handler_workflow.json"), "w"), indent=2, ensure_ascii=False)
print("écrit : scientific_agent_workflow.json, error_handler_workflow.json")
