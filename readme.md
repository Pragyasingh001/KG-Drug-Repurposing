Total rows scanned: 8,100,498
Rows kept:          148,695

148696 kg_filtered.csv (extra 1 is for header)

Breakdown by display relation:
  associated with        80,411
  contraindication       30,675
  target                 16,380
  indication              9,388
  enzyme                  5,317
  transporter             3,092
  off-label use           2,568
  carrier                   864

Gene nodes:    9,811
Drug nodes:    6,642
Disease nodes: 6,289

Total nodes: 22,742
Total relationships: 148,695

## Knowledge Graph Schema

The final Neo4j graph contains three main node types and eight relationship types.

### Node Types

| Node Label | Meaning |
|---|---|
| `Drug` | Medicines or chemical compounds from DrugBank |
| `Disease` | Diseases or medical conditions |
| `Gene` | Genes or proteins connected to drugs or diseases |

### Relationship Types

| Relationship Type | From Node → To Node | Meaning |
|---|---|---|
| `TARGET` | `Drug → Gene` | The drug directly acts on or targets this gene/protein. |
| `ENZYME` | `Drug → Gene` | The gene/protein is an enzyme involved with the drug. |
| `TRANSPORTER` | `Drug → Gene` | The gene/protein helps transport or move the drug. |
| `CARRIER` | `Drug → Gene` | The gene/protein carries or binds the drug. |
| `ASSOCIATED_WITH` | `Disease → Gene` | The disease is biologically linked with this gene/protein. |
| `INDICATION` | `Drug → Disease` | The drug is used to treat this disease. |
| `OFF_LABEL_USE` | `Drug → Disease` | The drug is used for this disease, but not as its main approved use. |
| `CONTRAINDICATION` | `Drug → Disease` | The drug should not be used for this disease or condition. |

### Graph Direction

Only meaningful forward relationships are stored in the graph:

```text
Drug → Gene
Disease → Gene
Drug → Disease