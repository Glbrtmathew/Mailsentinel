"""NetworkX graph analytics for sender–domain–URL–campaign threat intelligence."""

from __future__ import annotations

from typing import Any

import networkx as nx
from networkx.algorithms import community


class ThreatGraphAnalyzer:
    """Builds and analyzes heterogeneous threat graphs of senders, domains, URLs, and campaigns."""

    def __init__(self) -> None:
        self.graph: nx.Graph = nx.Graph()

    def build_from_records(
        self,
        email_rows: list[dict[str, Any]],
        url_rows: list[dict[str, Any]] | None = None,
        campaign_links: list[dict[str, Any]] | None = None,
    ) -> nx.Graph:
        """Construct heterogeneous graph from emails, URLs, and campaign memberships."""
        g = nx.Graph()

        for row in email_rows:
            eid = row.get("email_id")
            email_node = f"email:{eid}"
            g.add_node(
                email_node,
                node_type="email",
                label=f"Email #{eid}",
                risk_label=int(row.get("label", 0)) if row.get("label") is not None else None,
            )
            sender = row.get("sender")
            if sender:
                s_node = f"sender:{sender}"
                g.add_node(s_node, node_type="sender", label=str(sender))
                g.add_edge(email_node, s_node, relation="sent_by")

            s_dom = row.get("sender_domain")
            if s_dom:
                d_node = f"domain:{s_dom}"
                g.add_node(d_node, node_type="domain", label=str(s_dom))
                g.add_edge(email_node, d_node, relation="from_domain")
                if sender:
                    g.add_edge(f"sender:{sender}", d_node, relation="belongs_to_domain")

        for urow in url_rows or []:
            eid = urow.get("email_id")
            email_node = f"email:{eid}"
            url_val = urow.get("url")
            dom_val = urow.get("domain")
            if url_val:
                u_node = f"url:{str(url_val)[:120]}"
                g.add_node(u_node, node_type="url", label=str(url_val)[:60])
                if g.has_node(email_node):
                    g.add_edge(email_node, u_node, relation="contains_url")
                if dom_val:
                    d_node = f"domain:{dom_val}"
                    g.add_node(d_node, node_type="domain", label=str(dom_val))
                    g.add_edge(u_node, d_node, relation="hosted_on")

        for link in campaign_links or []:
            eid = link.get("email_id")
            cid = link.get("campaign_id")
            cname = link.get("campaign_name") or f"Campaign-{cid}"
            c_node = f"campaign:{cid}"
            g.add_node(c_node, node_type="campaign", label=str(cname))
            e_node = f"email:{eid}"
            if g.has_node(e_node):
                g.add_edge(e_node, c_node, relation="in_campaign", weight=float(link.get("similarity", 1.0)))

        self.graph = g
        return g

    def compute_analytics(self, top_n: int = 15) -> dict[str, Any]:
        """Compute centrality, connected components, and community structure."""
        g = self.graph
        if g.number_of_nodes() == 0:
            return {
                "num_nodes": 0,
                "num_edges": 0,
                "num_components": 0,
                "num_communities": 0,
                "top_degree_nodes": [],
                "top_betweenness_nodes": [],
                "node_type_counts": {},
            }

        deg_cent = nx.degree_centrality(g)
        # Approximate betweenness on large graphs for speed
        k_sample = min(150, g.number_of_nodes()) if g.number_of_nodes() > 300 else None
        btw_cent = nx.betweenness_centrality(g, k=k_sample, seed=42)

        components = list(nx.connected_components(g))
        communities_list = list(community.greedy_modularity_communities(g)) if g.number_of_edges() > 0 else []

        node_community: dict[str, int] = {}
        for idx, comm in enumerate(communities_list):
            for node in comm:
                node_community[node] = idx

        nx.set_node_attributes(g, node_community, "community_id")
        nx.set_node_attributes(g, deg_cent, "degree_centrality")
        nx.set_node_attributes(g, btw_cent, "betweenness_centrality")

        type_counts: dict[str, int] = {}
        for _, attrs in g.nodes(data=True):
            ntype = attrs.get("node_type", "unknown")
            type_counts[ntype] = type_counts.get(ntype, 0) + 1

        top_deg = sorted(deg_cent.items(), key=lambda x: x[1], reverse=True)[:top_n]
        top_btw = sorted(btw_cent.items(), key=lambda x: x[1], reverse=True)[:top_n]

        return {
            "num_nodes": g.number_of_nodes(),
            "num_edges": g.number_of_edges(),
            "num_components": len(components),
            "largest_component_size": max((len(c) for c in components), default=0),
            "num_communities": len(communities_list),
            "node_type_counts": type_counts,
            "top_degree_nodes": [
                {
                    "node": n,
                    "node_type": g.nodes[n].get("node_type"),
                    "label": g.nodes[n].get("label"),
                    "score": round(float(s), 5),
                    "degree": int(g.degree(n)),
                }
                for n, s in top_deg
            ],
            "top_betweenness_nodes": [
                {
                    "node": n,
                    "node_type": g.nodes[n].get("node_type"),
                    "label": g.nodes[n].get("label"),
                    "score": round(float(s), 5),
                }
                for n, s in top_btw
            ],
        }

    def export_subgraph(self, max_nodes: int = 200) -> dict[str, Any]:
        """Export highest-degree subgraph as JSON-serializable nodes and edges."""
        g = self.graph
        if g.number_of_nodes() == 0:
            return {"nodes": [], "edges": [], "analytics": self.compute_analytics()}

        if g.number_of_nodes() > max_nodes:
            ranked = sorted(g.degree, key=lambda item: item[1], reverse=True)[:max_nodes]
            keep_nodes = [n for n, _ in ranked]
            sub = g.subgraph(keep_nodes).copy()
        else:
            sub = g

        analytics = self.compute_analytics()
        nodes = [
            {
                "id": n,
                "label": attrs.get("label", n),
                "node_type": attrs.get("node_type", "unknown"),
                "degree": int(sub.degree(n)),
                "community_id": attrs.get("community_id", 0),
                "degree_centrality": round(float(attrs.get("degree_centrality", 0.0)), 4),
            }
            for n, attrs in sub.nodes(data=True)
        ]
        edges = [
            {
                "source": u,
                "target": v,
                "relation": attrs.get("relation", "linked"),
            }
            for u, v, attrs in sub.edges(data=True)
        ]
        return {"nodes": nodes, "edges": edges, "analytics": analytics}
