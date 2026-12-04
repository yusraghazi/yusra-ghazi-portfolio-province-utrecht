import WindChat from "./WindChat";

export default function App() {
  return (
    <>
      <div className="page-shell">
        <div className="page-container">
          <header className="page-header">
            <div className="page-logo">
              <svg width={22} height={22} viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round">
                <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
              </svg>
            </div>
            <div>
              <h1 className="page-header-title">Provincie Utrecht</h1>
              <p className="page-header-sub">Windenergie</p>
            </div>
          </header>

          <div className="page-layout">
            <main className="page-main">
              <h2 className="page-title">
                Windenergie in de<br />provincie Utrecht
              </h2>
              <p className="page-lead">
                De provincie Utrecht werkt aan een duurzame energietoekomst. Lees
                hieronder meer over windenergie, of stel uw vraag direct aan de
                assistent rechts op deze pagina.
              </p>

              <div className="page-cards">
                {[
                  { title: "Participatie", text: "Hoe kunt u meedoen aan besluitvorming over windenergie in uw omgeving." },
                  { title: "Locaties", text: "Welke gebieden zijn aangewezen voor mogelijke windparken in Utrecht." },
                  { title: "Regelgeving", text: "Wet- en regelgeving rondom windturbines en vergunningverlening." },
                  { title: "Duurzaamheid", text: "De bijdrage van windenergie aan de klimaatdoelen van de provincie." },
                ].map((card, i) => (
                  <article key={i} className="page-card">
                    <h3>{card.title}</h3>
                    <p>{card.text}</p>
                  </article>
                ))}
              </div>

              <div className="page-extra">
                <h3>Meer informatie</h3>
                <p>
                  Windenergie draagt bij aan de energietransitie in Utrecht. De provincie
                  betrekt inwoners, gemeenten en andere partijen bij plannen voor
                  windturbines en windparken.
                </p>
                <p>
                  Heeft u een specifieke vraag? Gebruik de chat rechts op de pagina, of het icoon
                  rechtsonder als u verderop op de pagina bent.
                </p>
              </div>
            </main>

            <aside className="page-aside">
              <p className="page-aside-label">Windenergie assistent</p>
              <WindChat variant="embedded" />
            </aside>
          </div>
        </div>
      </div>

      <WindChat variant="widget" />
    </>
  );
}
