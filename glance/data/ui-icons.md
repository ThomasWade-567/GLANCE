# ui-icons.onnx

A small classifier for common user-interface icons (save, settings, close...), used by `glance/ui_icons.py`. Input: the shape of one icon as 40×40 numbers (how much each pixel differs from the background). Output: one score per name below, plus "not one of these". About 1 million parameters, stored as 16-bit numbers.

It was trained from scratch for GLANCE on drawings from the open-source icon sets below (taken from the [Iconify](https://iconify.design/) packages), rendered at screen sizes in light and dark colors, with letters, words, snippets of public photos (Open Images, CC BY 2.0) and other icons as counter-examples. The drawings themselves are not included. No screenshots of any program were used. Icons in sets under other licenses were used only for testing.

## Icon sets

| Set | Author | License |
|---|---|---|
| [Akar Icons](https://github.com/artcoholic/akar-icons) | Arturo Wibawa | MIT |
| [Ant Design Icons](https://github.com/ant-design/ant-design-icons) | HeskeyBaozi | MIT |
| [Bootstrap Icons](https://github.com/twbs/icons) | The Bootstrap Authors | MIT |
| [BoxIcons v2](https://github.com/box-icons/boxicons) | Boxicons | MIT |
| [Carbon](https://github.com/carbon-design-system/carbon/tree/main/packages/icons) | IBM | Apache-2.0 |
| [Clarity](https://github.com/vmware/clarity) | VMware | MIT |
| [Cuida Icons](https://github.com/Sysvale/cuida-icons) | Sysvale | Apache-2.0 |
| [Element Plus](https://github.com/element-plus/element-plus-icons) | Element Plus | MIT |
| [Eva Icons](https://github.com/akveo/eva-icons/) | Akveo | MIT |
| [Feather Icons](https://github.com/feathericons/feather) | Cole Bemis | MIT |
| [Flat Color Icons](https://github.com/icons8/flat-Color-icons) | Icons8 | MIT |
| [Fluent UI System Icons](https://github.com/microsoft/fluentui-system-icons) | Microsoft Corporation | MIT |
| [Fluent UI System Color Icons](https://github.com/microsoft/fluentui-system-icons) | Microsoft Corporation | MIT |
| [Fluent Emoji Flat](https://github.com/microsoft/fluentui-emoji) | Microsoft Corporation | MIT |
| [FormKit Icons](https://github.com/formkit/formkit/tree/master/packages/icons) | FormKit, Inc | MIT |
| [css.gg](https://github.com/astrit/css.gg) | Astrit | MIT |
| [Gravity UI Icons](https://github.com/gravity-ui/icons/) | YANDEX LLC | MIT |
| [HeroIcons](https://github.com/tailwindlabs/heroicons) | Refactoring UI Inc | MIT |
| [Huge Icons](https://icon-sets.iconify.design/icon-sets/hugeicons/) | Hugeicons | MIT |
| [Humbleicons](https://github.com/zraly/humbleicons) | Jiří Zralý | MIT |
| [Google Material Icons](https://github.com/material-icons/material-icons) | Material Design Authors | Apache-2.0 |
| [IconPark](https://github.com/bytedance/IconPark) | ByteDance | Apache-2.0 |
| [IconPark Outline](https://github.com/bytedance/IconPark) | ByteDance | Apache-2.0 |
| [Iconoir](https://github.com/iconoir-icons/iconoir) | Luca Burgio | MIT |
| [IonIcons](https://github.com/ionic-team/ionicons) | Ben Sperry | MIT |
| [Jam Icons](https://github.com/michaelampr) | Michael Amprimo | MIT |
| [Lucide](https://github.com/lucide-icons/lucide) | Lucide Contributors | ISC |
| [Majesticons](https://github.com/halfmage/majesticons) | Gerrit Halfmann | MIT |
| [Material Symbols](https://github.com/google/material-design-icons) | Google | Apache-2.0 |
| [Material Design Icons](https://github.com/Templarian/MaterialDesign) | Pictogrammers | Apache-2.0 |
| [Meteor Icons](https://github.com/zkreations/icons) | zkreations | MIT |
| [MingCute Icon](https://github.com/Richard9394/MingCute) | MingCute Design | Apache-2.0 |
| [Myna UI Icons](https://github.com/praveenjuge/mynaui-icons) | Praveen Juge | MIT |
| [Nimbus](https://github.com/cyberalien/nimbus-icons) | Linkedstore S.A. | MIT |
| [Octicons](https://github.com/primer/octicons/) | GitHub | MIT |
| [OpenSearch UI](https://github.com/opensearch-project/oui) | OpenSearch Contributors | Apache-2.0 |
| [Phosphor](https://github.com/phosphor-icons/core) | Phosphor Icons | MIT |
| [Prime Icons](https://github.com/primefaces/primeicons) | PrimeTek | MIT |
| [ProIcons](https://github.com/ProCode-Software/proicons) | ProCode | MIT |
| [Qlementine Icons](https://github.com/oclero/qlementine-icons) | Olivier Cléro | MIT |
| [Radix Icons](https://github.com/radix-ui/icons) | WorkOS | MIT |
| [Remix Icon](https://github.com/cyberalien/RemixIcon) | Remix Design | Apache-2.0 |
| [Stash Icons](https://github.com/stash-ui/icons) | Pingback LLC | MIT |
| [System UIcons](https://github.com/CoreyGinnivan/system-uicons) | Corey Ginnivan | Unlicense |
| [Tabler Icons](https://github.com/tabler/tabler-icons) | Paweł Kuna | MIT |
| [Teenyicons](https://github.com/teenyicons/teenyicons) | smhmd | MIT |
| [Unicons](https://github.com/Iconscout/unicons) | Iconscout | Apache-2.0 |
| [Zondicons](https://github.com/dukestreetstudio/zondicons) | Steve Schoger | MIT |

## Names (230)

save, settings, search, zoom in, zoom out, close, close (in a circle), menu, more, more (vertical dots), add, add (in a circle), add (in a square), minus, minus (in a circle), check mark, check mark (in a circle), check mark (in a square), double check, arrow left, arrow right, arrow up, arrow down, chevron left, chevron right, chevron up, chevron down, double chevron left, double chevron right, undo, redo, refresh, history, home, folder, folder (open), new folder, file, file with text, new file, copy, cut, delete, edit, write a new message, eraser, paint brush, color palette, eyedropper, paint bucket, crop, ruler, layers, text, bold, italic, underline, strikethrough, align left, align center, align right, bulleted list, numbered list, checklist, link, unlink, attach, image, camera, video, video off, microphone, microphone off, volume, volume low, volume muted, headphones, music, play, play (in a circle), pause, record, next track, previous track, fast forward, rewind, shuffle, repeat, full screen, exit full screen, move, open in new window, arrow up right, download, upload, cloud, cloud download, cloud upload, share, send, mail, inbox, reply, comment, phone, notifications, notifications off, calendar, clock, alarm clock, timer, hourglass, user, users, add user, account (in a circle), log in, log out, lock, unlock, key, shield, fingerprint, show (eye), hide (crossed-out eye), star, favorite (heart), like (thumb up), dislike (thumb down), bookmark, flag, tag, pin, location, map, globe, compass, filter, sort, sliders, grid view, table, columns, sidebar, dashboard, bar chart, line chart, pie chart, code, terminal, bug, branch, database, server, printer, keyboard, mouse, computer screen, laptop, smartphone, battery, wifi, bluetooth, power, plug, lightning, light bulb, light mode (sun), dark mode (moon), fire, sparkles (AI), magic wand, robot (AI), info, help, warning, error, blocked, shopping cart, shopping bag, store, gift, credit card, wallet, dollar, calculator, book, book (open), graduation cap, trophy, crown, medal, gamepad, puzzle (extension), rocket, target, emoji, briefcase, building, archive, car, truck, airplane, tools, qr code, barcode, scan, translate, accessibility, cookie, coffee, leaf, umbrella, pulse (activity), rss, cast to screen, newspaper, chat bubbles (conversation), hand, cursor, at sign, hash, quote, circle, square (stop or empty box), box (package or 3D object), clipboard (paste), backspace, triangle down (open a list / collapse), triangle up (collapse)
